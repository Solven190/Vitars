//! Dual-run SA uniform shapes, written from zero for
//! the refounded renderer: the same banks, ring
//! placements and draw binding shapes through the proven
//! judgements and through `uniforms`, comparing every
//! binding, offset, range, arena byte, group, dynamic
//! offset, pad and count exactly, and pixels on
//! lavapipe where a shape records. A difference here is
//! a graphics difference, never averaged away.

use ash::vk;

use super::*;
use crate::vulkan::descriptors::guest_set_bindings;
use crate::vulkan::frame::UploadRing;
use crate::vulkan::scene_gates::PlanError;
use crate::vulkan::scene_plan_spares::{
    ArenaBytes, ArenaFamily, arena_reserve, arena_reserve_estimate,
};
use crate::vulkan::{ProvenBufferBinding, ProvenDrawBinding, SetPlanSpares, plan_scene_sets};

fn limits() -> UniformLimits {
    UniformLimits {
        max_uniform_range: 64 * 1024,
        min_uniform_align: 256,
        min_storage_align: 64,
    }
}

fn kind_of(kind: DescriptorKind) -> vk::DescriptorType {
    match kind {
        DescriptorKind::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
        DescriptorKind::UniformDynamic => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
        DescriptorKind::Storage => vk::DescriptorType::STORAGE_BUFFER,
        DescriptorKind::StorageDynamic => vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
        DescriptorKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        DescriptorKind::Sampler => vk::DescriptorType::SAMPLER,
        DescriptorKind::InputAttachment => vk::DescriptorType::INPUT_ATTACHMENT,
    }
}

#[test]
fn ring_placement_matches_the_proven_upload_ring() {
    // Every head, length and alignment the arena spells,
    // against the proven placement arithmetic whole.
    for head in [0u64, 1, 15, 16, 17, 255, 256, 4097] {
        for len in [0u64, 1, 16, 32, 112, 4096] {
            for align in [1u64, 4, 16, 64, 256] {
                let proven = UploadRing::place(head, len, align, UNIFORM_CAP);
                let mut ring = UniformRing::default();
                if head > 0 {
                    ring.place(head, 1).expect("seed head");
                }
                match (proven, ring.place(len, align)) {
                    (Some((offset, end)), Ok(placement)) => {
                        assert_eq!(
                            (placement.offset, placement.end),
                            (offset, end),
                            "head {head} len {len} align {align}"
                        );
                        assert_eq!(placement.pad, offset - head);
                    }
                    (None, Err(refusal)) => {
                        assert_eq!(refusal.reason, IneligibleReason::ResourceLimit);
                        assert_eq!(ring.head(), head, "refusal moved the head");
                    }
                    (proven, mine) => {
                        panic!("head {head} len {len} align {align}: {proven:?} vs {mine:?}")
                    }
                }
            }
        }
    }
    // Past the cap and overflowing refuse on both sides.
    for (len, align) in [(UNIFORM_CAP + 16, 16), (u64::MAX, 16), (16, u64::MAX)] {
        let proven = UploadRing::place(0, len, align, UNIFORM_CAP);
        let mut ring = UniformRing::default();
        match (proven, ring.place(len, align)) {
            (Some((offset, end)), Ok(placement)) => {
                assert_eq!((placement.offset, placement.end), (offset, end));
            }
            (None, Err(_)) => assert_eq!(ring.head(), 0),
            (proven, mine) => panic!("len {len} align {align}: {proven:?} vs {mine:?}"),
        }
    }
    // The reserve estimate spells the proven one exact.
    let draws = [(16usize, 32usize, 8usize), (0, 0, 0), (usize::MAX, 1, 1)];
    for align in [16usize, 256] {
        assert_eq!(
            uniform_reserve_estimate(draws, align),
            arena_reserve_estimate(draws, align),
            "align {align}"
        );
    }
}

/// The proven SA placement, composed as the proven draw
/// plan composes it: lanes judged, the bank deduped by
/// allocation and range in the scene map, placed in the
/// arena at the uniform alignment, zero-padded or
/// truncated in place, accounting beside it.
struct ProvenBanks {
    arena: Vec<u8>,
    bytes: ArenaBytes,
    placed: FxHashMap<(usize, usize), (Arc<[u8]>, u64)>,
    hits: u64,
    hit_bytes: u64,
}

impl ProvenBanks {
    fn new() -> Self {
        Self {
            arena: Vec::new(),
            bytes: ArenaBytes::default(),
            placed: FxHashMap::default(),
            hits: 0,
            hit_bytes: 0,
        }
    }

    fn bind(
        &mut self,
        set: u32,
        lanes: u32,
        source: &Arc<[u8]>,
        limits: UniformLimits,
    ) -> Result<Option<ProvenBufferBinding>, IneligibleReason> {
        if lanes == 0 {
            return Ok(None);
        }
        if (lanes.div_ceil(4) as u64) * 16 > limits.max_uniform_range {
            return Err(IneligibleReason::ResourceLimit);
        }
        let len = (lanes.div_ceil(4) as usize) * 16;
        let uniform_align = (limits.min_uniform_align as usize).max(16);
        let key = (Arc::as_ptr(source) as *const u8 as usize, len);
        let offset = {
            let Self {
                arena,
                bytes,
                placed,
                hits,
                hit_bytes,
            } = self;
            match placed.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry)
                    if Arc::ptr_eq(&entry.get().0, source) =>
                {
                    *hits += 1;
                    *hit_bytes += len as u64;
                    entry.get().1
                }
                entry => {
                    let before = arena.len() as u64;
                    let offset =
                        arena_reserve(arena, len, uniform_align).map_err(|why| match why {
                            PlanError::Ineligible(reason) => reason,
                            PlanError::Vulkan(why) => panic!("arena reserve: {why:?}"),
                        })?;
                    bytes.pad += offset - before;
                    bytes.add(ArenaFamily::Sa, len as u64);
                    let take = source.len().min(len);
                    arena[offset as usize..offset as usize + take].copy_from_slice(&source[..take]);
                    match entry {
                        std::collections::hash_map::Entry::Occupied(mut entry) => {
                            *entry.get_mut() = (source.clone(), offset);
                        }
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            entry.insert((source.clone(), offset));
                        }
                    }
                    offset
                }
            }
        };
        Ok(Some(ProvenBufferBinding {
            set,
            binding: 0,
            offset,
            range: len as u64,
            ty: vk::DescriptorType::UNIFORM_BUFFER,
        }))
    }
}

#[test]
fn sa_banks_match_the_proven_arena_exactly() {
    let vertex: Arc<[u8]> = Arc::from((0..64u8).collect::<Vec<_>>());
    let equal: Arc<[u8]> = Arc::from((0..64u8).collect::<Vec<_>>());
    let short: Arc<[u8]> = Arc::from(vec![0xaau8; 7]);
    let empty: Arc<[u8]> = Arc::from(&[][..]);
    // One scene's binds in draw order: both stages, a
    // dedup hit, equal content apart, one allocation at
    // wider and narrower ranges, a short capture, an
    // empty capture and a stage with no lanes.
    let sequence: [(SaStage, u32, &Arc<[u8]>); 10] = [
        (SaStage::Vertex, 4, &vertex),
        (SaStage::Fragment, 8, &short),
        (SaStage::Vertex, 4, &vertex),
        (SaStage::Fragment, 4, &vertex),
        (SaStage::Vertex, 4, &equal),
        (SaStage::Vertex, 16, &vertex),
        (SaStage::Vertex, 1, &vertex),
        (SaStage::Fragment, 5, &empty),
        (SaStage::Fragment, 0, &short),
        (SaStage::Fragment, 8, &short),
    ];
    for align in [1u64, 16, 64, 256] {
        let limits = UniformLimits {
            min_uniform_align: align,
            ..limits()
        };
        let mut proven = ProvenBanks::new();
        let mut ring = UniformRing::default();
        let mut banks = SaBanks::new();
        let mut arena: Vec<u8> = Vec::new();
        for (stage, lanes, source) in sequence {
            let expected = proven
                .bind(stage.set(), lanes, source, limits)
                .expect("proven bind");
            let mine = banks
                .bind(&mut ring, stage, lanes, source, limits)
                .expect("refounded bind");
            match (expected, mine) {
                (None, None) => {}
                (Some(expected), Some(mine)) => {
                    assert_eq!(
                        (
                            mine.binding.set,
                            mine.binding.binding,
                            mine.binding.offset,
                            mine.binding.range,
                            kind_of(mine.binding.kind)
                        ),
                        (
                            expected.set,
                            expected.binding,
                            expected.offset,
                            expected.range,
                            expected.ty
                        ),
                        "align {align} stage {stage:?} lanes {lanes}"
                    );
                    if mine.fresh {
                        arena.resize((mine.binding.offset + mine.binding.range) as usize, 0);
                        let at = mine.binding.offset as usize;
                        write_bank(&mut arena[at..at + mine.binding.range as usize], source);
                    }
                }
                (expected, mine) => panic!(
                    "align {align} stage {stage:?} lanes {lanes}: \
                     proven {} refounded {}",
                    expected.is_some(),
                    mine.is_some()
                ),
            }
        }
        assert_eq!(arena, proven.arena, "align {align} arena bytes");
        assert_eq!(ring.head(), proven.arena.len() as u64);
        assert_eq!(ring.pad(), proven.bytes.pad, "align {align} pad");
        assert_eq!(banks.upload_bytes(), proven.bytes.sa);
        assert_eq!(banks.hits(), proven.hits);
        assert_eq!(banks.hit_bytes(), proven.hit_bytes);
        assert_eq!(
            proven.bytes.total(),
            proven.arena.len() as u64,
            "proven accounting whole"
        );
    }
    // Past the uniform range refuses on both sides and
    // places nothing; the range itself binds.
    let exact = UniformLimits {
        max_uniform_range: 32,
        ..limits()
    };
    let mut proven = ProvenBanks::new();
    let mut ring = UniformRing::default();
    let mut banks = SaBanks::new();
    assert_eq!(
        proven.bind(0, 9, &vertex, exact).err(),
        Some(IneligibleReason::ResourceLimit)
    );
    let refusal = banks
        .bind(&mut ring, SaStage::Vertex, 9, &vertex, exact)
        .expect_err("past range");
    assert_eq!(refusal.reason, IneligibleReason::ResourceLimit);
    assert!(proven.arena.is_empty() && ring.head() == 0 && banks.is_empty());
    assert!(proven.bind(0, 8, &vertex, exact).is_ok());
    assert!(
        banks
            .bind(&mut ring, SaStage::Vertex, 8, &vertex, exact)
            .is_ok()
    );
    // The SA kind spells the proven layout's, dynamic
    // exactly where the device counts carry it.
    for (max_uniform, max_storage) in [(2u32, 1u32), (1, 1), (2, 0), (8, 4), (0, 0)] {
        let (sets, dynamic) = guest_set_bindings(
            max_uniform,
            max_storage,
            4,
            4,
            [None, None],
            0,
            0,
            false,
            false,
        );
        let shape = judge_sa(SaStage::Vertex, 4, limits())
            .expect("judged")
            .expect("binding");
        assert_eq!(kind_of(shape.kind(dynamic)), sets[0][0].1);
        assert_eq!(kind_of(shape.kind(dynamic)), sets[1][0].1);
    }
}

/// One shape draw owning its bindings in both spellings.
struct ShapeDraw {
    pipeline: usize,
    dynamic: bool,
    needs_dest: bool,
    bindings: Vec<BufferBinding>,
}

fn shape_draw(
    pipeline: usize,
    dynamic: bool,
    needs_dest: bool,
    bindings: &[(u32, u32, u64, u64, DescriptorKind)],
) -> ShapeDraw {
    ShapeDraw {
        pipeline,
        dynamic,
        needs_dest,
        bindings: bindings
            .iter()
            .map(|&(set, binding, offset, range, kind)| BufferBinding {
                set,
                binding,
                offset,
                range,
                kind,
            })
            .collect(),
    }
}

fn uniform(set: u32, offset: u64, range: u64) -> (u32, u32, u64, u64, DescriptorKind) {
    (set, 0, offset, range, DescriptorKind::Uniform)
}

fn compare_plan(name: &str, draws: &[ShapeDraw], dest_input: bool, arena_len: u64) {
    let mine_draws: Vec<DrawUniforms<'_>> = draws
        .iter()
        .map(|draw| DrawUniforms {
            pipeline: draw.pipeline,
            dynamic: draw.dynamic,
            needs_dest: draw.needs_dest,
            bindings: &draw.bindings,
        })
        .collect();
    let proven_bindings: Vec<Vec<ProvenBufferBinding>> = draws
        .iter()
        .map(|draw| {
            draw.bindings
                .iter()
                .map(|binding| ProvenBufferBinding {
                    set: binding.set,
                    binding: binding.binding,
                    offset: binding.offset,
                    range: binding.range,
                    ty: kind_of(binding.kind),
                })
                .collect()
        })
        .collect();
    let proven_draws: Vec<ProvenDrawBinding<'_>> = draws
        .iter()
        .zip(&proven_bindings)
        .map(|(draw, bindings)| ProvenDrawBinding {
            pipeline: draw.pipeline,
            dynamic: draw.dynamic,
            samplers: (0, 0),
            uniforms: bindings,
            textures: &[],
            needs_dest: draw.needs_dest,
        })
        .collect();
    // Twice: fresh spares, then the spares a submitted
    // scene handed back, on both sides.
    let mut planner = UniformPlanner::new();
    let mut spares = SetPlanSpares::default();
    for round in 0..2 {
        let mine = planner.plan(&mine_draws, dest_input, arena_len);
        let proven = plan_scene_sets(&proven_draws, dest_input, arena_len, &mut spares);
        assert_eq!(
            mine.groups.len(),
            proven.groups.len(),
            "{name} round {round} groups"
        );
        for (mine_group, proven_group) in mine.groups.iter().zip(&proven.groups) {
            assert_eq!(
                mine_group.pipeline, proven_group.pipeline,
                "{name} pipeline"
            );
            assert_eq!(
                mine_group.needs_dest, proven_group.needs_dest,
                "{name} dest"
            );
            assert_eq!(
                mine_group
                    .bindings
                    .iter()
                    .map(|held| (
                        held.set,
                        held.binding,
                        held.offset,
                        held.range,
                        kind_of(held.kind)
                    ))
                    .collect::<Vec<_>>(),
                proven_group
                    .bindings
                    .iter()
                    .map(|held| (held.set, held.binding, held.offset, held.range, held.ty))
                    .collect::<Vec<_>>(),
                "{name} round {round} group bindings"
            );
        }
        assert_eq!(mine.draw_group, proven.draw_group, "{name} draw groups");
        assert_eq!(
            mine.offsets
                .iter()
                .map(|offsets| (offsets.values, offsets.count))
                .collect::<Vec<_>>(),
            proven
                .offsets
                .iter()
                .map(|offsets| (offsets.values, offsets.count))
                .collect::<Vec<_>>(),
            "{name} round {round} dynamic offsets"
        );
        assert_eq!(mine.descriptors, proven.descriptors, "{name} descriptors");
        assert_eq!(mine.writes, proven.writes, "{name} writes");
        assert_eq!(mine.arena_pad, proven.arena_pad, "{name} arena pad");
        assert_eq!(
            mine.fallback_groups, proven.fallback_groups,
            "{name} fallback groups"
        );
        assert_eq!(
            mine.fallback_draws, proven.fallback_draws,
            "{name} fallback draws"
        );
        // The proven sets add the one deduplicated empty
        // texture set these shapes spell.
        let texture_sets = u32::from(!draws.is_empty());
        assert_eq!(mine.sets() + texture_sets, proven.sets, "{name} sets");
        planner.absorb(mine);
        spares.absorb(proven);
    }
}

#[test]
fn set_plan_matches_the_proven_plan_exactly() {
    let u = DescriptorKind::Uniform;
    let s = DescriptorKind::Storage;
    // An empty scene and draws binding nothing.
    compare_plan("empty", &[], false, 0);
    compare_plan(
        "no bindings dynamic",
        &[
            shape_draw(1, true, false, &[]),
            shape_draw(1, true, false, &[]),
        ],
        false,
        0,
    );
    compare_plan(
        "no bindings mixed dynamic",
        &[
            shape_draw(1, true, false, &[]),
            shape_draw(1, false, false, &[]),
        ],
        false,
        0,
    );
    // Sharing whole: shuffled order, ranges differing,
    // the clip block beside both SA banks.
    compare_plan(
        "sharing",
        &[
            shape_draw(
                7,
                true,
                false,
                &[uniform(3, 512, 112), uniform(0, 0, 16), uniform(1, 256, 32)],
            ),
            shape_draw(
                7,
                true,
                false,
                &[
                    uniform(0, 1024, 16),
                    uniform(1, 1280, 48),
                    uniform(3, 1536, 112),
                ],
            ),
            shape_draw(
                7,
                true,
                false,
                &[
                    uniform(0, 2048, 16),
                    uniform(1, 2304, 32),
                    uniform(3, 2560, 112),
                ],
            ),
        ],
        false,
        4096,
    );
    // Groups split by pipeline, destination need and
    // shape; a storage window spells its own kind.
    compare_plan(
        "splits",
        &[
            shape_draw(1, true, false, &[uniform(0, 0, 16)]),
            shape_draw(2, true, false, &[uniform(0, 256, 16)]),
            shape_draw(1, true, true, &[uniform(0, 512, 16)]),
            shape_draw(1, true, false, &[(0, 1, 768, 64, s), uniform(0, 1024, 16)]),
            shape_draw(1, true, false, &[uniform(0, 1280, 16)]),
            shape_draw(1, true, true, &[uniform(0, 1536, 16)]),
        ],
        true,
        4096,
    );
    compare_plan(
        "splits sampled dest",
        &[
            shape_draw(1, true, true, &[uniform(0, 0, 16)]),
            shape_draw(1, true, true, &[uniform(0, 256, 16)]),
        ],
        false,
        512,
    );
    // Plain layouts fall back; dynamic neighbours of
    // another pipeline keep sharing.
    compare_plan(
        "plain fallback",
        &[
            shape_draw(1, false, false, &[uniform(0, 0, 16), uniform(1, 256, 32)]),
            shape_draw(1, false, false, &[uniform(0, 512, 16), uniform(1, 768, 32)]),
            shape_draw(2, true, false, &[uniform(0, 1024, 16)]),
            shape_draw(2, true, false, &[uniform(0, 1280, 16)]),
        ],
        false,
        2048,
    );
    // One pipeline spelled dynamic and plain is two
    // shapes, never one group.
    compare_plan(
        "dynamic and plain one pipeline",
        &[
            shape_draw(3, true, false, &[uniform(0, 0, 16)]),
            shape_draw(3, false, false, &[uniform(0, 256, 16)]),
            shape_draw(3, true, false, &[uniform(0, 512, 16)]),
        ],
        false,
        1024,
    );
    // The pad at the cap shares and names it; past it
    // the group falls back and asks no pad, while a
    // sharing neighbour still names its own.
    compare_plan(
        "pad at cap",
        &[
            shape_draw(1, true, false, &[uniform(0, 0, SHARED_PAD_CAP)]),
            shape_draw(1, true, false, &[uniform(0, 256, 16)]),
        ],
        false,
        272,
    );
    compare_plan(
        "pad past cap",
        &[
            shape_draw(1, true, false, &[uniform(0, 0, SHARED_PAD_CAP + 288)]),
            shape_draw(1, true, false, &[uniform(0, 256, 16)]),
            shape_draw(2, true, false, &[uniform(0, 512, 4096)]),
            shape_draw(2, true, false, &[uniform(0, 768, 16)]),
        ],
        false,
        1024,
    );
    // Six bindings outrun the offset array and fall
    // back whole, the sixth unspelled on both sides.
    let six: Vec<_> = (0..6u32)
        .map(|binding| (0, binding, u64::from(binding) * 256, 16, u))
        .collect();
    compare_plan(
        "six bindings",
        &[
            shape_draw(1, true, false, &six),
            shape_draw(1, true, false, &six),
        ],
        false,
        4096,
    );
    // An offset past u32 truncates in the dynamic word
    // on both sides; the ring cap keeps it unreachable
    // in a scene, and the spelling still agrees.
    compare_plan(
        "offset past u32",
        &[
            shape_draw(1, true, false, &[uniform(0, u64::from(u32::MAX) + 256, 16)]),
            shape_draw(1, true, false, &[uniform(0, 0, 16)]),
        ],
        false,
        u64::from(u32::MAX) + 512,
    );
    // Every binding a guest draw spells, both windows
    // storage and uniform beside the banks and clip.
    compare_plan(
        "full draw",
        &[
            shape_draw(
                9,
                true,
                true,
                &[
                    uniform(0, 0, 64),
                    (0, 1, 256, 128, s),
                    uniform(1, 512, 32),
                    (1, 1, 768, 64, u),
                    uniform(3, 1024, 112),
                ],
            ),
            shape_draw(
                9,
                true,
                true,
                &[
                    uniform(0, 1280, 64),
                    (0, 1, 1536, 256, s),
                    uniform(1, 2048, 32),
                    (1, 1, 2304, 64, u),
                    uniform(3, 2560, 112),
                ],
            ),
        ],
        true,
        4096,
    );
}

/// One recorded shape: the arena bytes, each draw's
/// group and offsets, and whether the layouts bind
/// dynamically.
struct RecordShape {
    arena: Vec<u8>,
    groups: Vec<Vec<BufferBinding>>,
    draw_group: Vec<usize>,
    offsets: Vec<DynamicOffsets>,
    dynamic: bool,
}

const SA_WGSL: &str = "struct Sa { data: array<vec4<u32>, 2> };\n\
     @group(0) @binding(0) var<uniform> vsa: Sa;\n\
     @group(1) @binding(0) var<uniform> fsa: Sa;\n\
     struct Clip { range: vec4<f32>, fit: vec4<f32>, vp: vec4<f32>, \
                   tex_bias: array<vec4<f32>, 4> };\n\
     @group(3) @binding(0) var<uniform> clip: Clip;\n\
     @vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {\n\
     \x20 var pos = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), \
                                          vec2<f32>(-1.0, 3.0));\n\
     \x20 let scale = bitcast<f32>(vsa.data[0].x);\n\
     \x20 return vec4<f32>(pos[i] * scale, 0.0, 1.0);\n}\n\
     @fragment fn fs_main() -> @location(0) vec4<f32> {\n\
     \x20 return bitcast<vec4<f32>>(fsa.data[0]) \
              + bitcast<vec4<f32>>(fsa.data[1]) * 0.0 + clip.range * 0.0;\n}";

fn record(shape: &RecordShape, words: &[u32]) -> Option<Vec<u8>> {
    let (width, height) = (8u32, 4u32);
    let required = std::env::var("VITARS_REQUIRE_VULKAN").is_ok_and(|value| {
        !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    });
    let entry = match unsafe { ash::Entry::load() } {
        Ok(entry) => entry,
        Err(why) => {
            assert!(!required, "Vulkan required but loader failed: {why}");
            return None;
        }
    };
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default()
                .application_info(&vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_0)),
            None,
        )
    }
    .expect("instance");
    let found = unsafe { instance.enumerate_physical_devices() }
        .expect("devices")
        .into_iter()
        .find_map(|physical| {
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(physical) };
            families
                .iter()
                .position(|family| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .map(|family| (physical, family as u32))
        });
    let (physical, family) = match found {
        Some(found) => found,
        None => {
            assert!(!required, "Vulkan required but no graphics device");
            unsafe { instance.destroy_instance(None) };
            return None;
        }
    };
    let priorities = [1.0f32];
    let device = unsafe {
        instance.create_device(
            physical,
            &vk::DeviceCreateInfo::default().queue_create_infos(&[
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&priorities),
            ]),
            None,
        )
    }
    .expect("device");
    let queue = unsafe { device.get_device_queue(family, 0) };
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
    let allocate = |requirements: vk::MemoryRequirements, wanted: vk::MemoryPropertyFlags| {
        let index = (0..memory.memory_type_count)
            .find(|i| {
                requirements.memory_type_bits & (1 << i) != 0
                    && memory.memory_types[*i as usize]
                        .property_flags
                        .contains(wanted)
            })
            .expect("memory type");
        unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(index),
                None,
            )
        }
        .expect("memory")
    };
    let make_buffer = |size: u64, usage: vk::BufferUsageFlags, wanted: vk::MemoryPropertyFlags| {
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size.max(16))
                    .usage(usage),
                None,
            )
        }
        .expect("buffer");
        let memory = allocate(
            unsafe { device.get_buffer_memory_requirements(buffer) },
            wanted,
        );
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }.expect("bind buffer");
        (buffer, memory)
    };

    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )
    }
    .expect("image");
    let image_memory = allocate(
        unsafe { device.get_image_memory_requirements(image) },
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    );
    unsafe { device.bind_image_memory(image, image_memory, 0) }.expect("bind image");
    let colour_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(colour_range),
            None,
        )
    }
    .expect("view");
    let render_pass = unsafe {
        device.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&[vk::AttachmentDescription::default()
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)])
                .subpasses(&[vk::SubpassDescription::default()
                    .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                    .color_attachments(&[vk::AttachmentReference {
                        attachment: 0,
                        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    }])]),
            None,
        )
    }
    .expect("render pass");
    let framebuffer = unsafe {
        device.create_framebuffer(
            &vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&[view])
                .width(width)
                .height(height)
                .layers(1),
            None,
        )
    }
    .expect("framebuffer");

    let (arena_buffer, arena_memory) = make_buffer(
        shape.arena.len() as u64 + 4096,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    );
    let mapped = unsafe {
        device.map_memory(
            arena_memory,
            0,
            shape.arena.len() as u64,
            vk::MemoryMapFlags::empty(),
        )
    }
    .expect("map arena") as *mut u8;
    unsafe { std::ptr::copy_nonoverlapping(shape.arena.as_ptr(), mapped, shape.arena.len()) };
    unsafe { device.unmap_memory(arena_memory) };

    let ty = if shape.dynamic {
        vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
    } else {
        vk::DescriptorType::UNIFORM_BUFFER
    };
    let stage_layout = |stages: vk::ShaderStageFlags| {
        unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(0)
                        .descriptor_type(ty)
                        .descriptor_count(1)
                        .stage_flags(stages),
                ]),
                None,
            )
        }
        .expect("stage layout")
    };
    let layouts = [
        stage_layout(vk::ShaderStageFlags::VERTEX),
        stage_layout(vk::ShaderStageFlags::FRAGMENT),
        unsafe {
            device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None)
        }
        .expect("empty layout"),
        stage_layout(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
    ];
    let group_count = shape.groups.len();
    let pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&[vk::DescriptorPoolSize::default()
                    .ty(ty)
                    .descriptor_count((group_count * 3) as u32)])
                .max_sets((group_count * 3 + 1) as u32),
            None,
        )
    }
    .expect("descriptor pool");
    let mut alloc_layouts = Vec::new();
    for _ in 0..group_count {
        alloc_layouts.extend_from_slice(&[layouts[0], layouts[1], layouts[3]]);
    }
    alloc_layouts.push(layouts[2]);
    let sets = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&alloc_layouts),
        )
    }
    .expect("descriptor sets");
    let buffer_infos: Vec<vk::DescriptorBufferInfo> = shape
        .groups
        .iter()
        .flat_map(|group| group.iter())
        .map(|binding| {
            vk::DescriptorBufferInfo::default()
                .buffer(arena_buffer)
                .offset(binding.offset)
                .range(binding.range)
        })
        .collect();
    let mut writes = Vec::new();
    let mut info_at = 0usize;
    for (group_index, group) in shape.groups.iter().enumerate() {
        for binding in group {
            let slot = if binding.set == 3 {
                2
            } else {
                binding.set as usize
            };
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[group_index * 3 + slot])
                    .dst_binding(binding.binding)
                    .descriptor_type(kind_of(binding.kind))
                    .buffer_info(std::slice::from_ref(&buffer_infos[info_at])),
            );
            info_at += 1;
        }
    }
    unsafe { device.update_descriptor_sets(&writes, &[]) };

    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
    }
    .expect("shader module");
    let layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
            None,
        )
    }
    .expect("pipeline layout");
    let (vs_name, fs_name) = (c"vs_main", c"fs_main");
    let pipeline = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            &[vk::GraphicsPipelineCreateInfo::default()
                .stages(&[
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::VERTEX)
                        .module(module)
                        .name(vs_name),
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::FRAGMENT)
                        .module(module)
                        .name(fs_name),
                ])
                .vertex_input_state(&vk::PipelineVertexInputStateCreateInfo::default())
                .input_assembly_state(
                    &vk::PipelineInputAssemblyStateCreateInfo::default()
                        .topology(vk::PrimitiveTopology::TRIANGLE_LIST),
                )
                .viewport_state(
                    &vk::PipelineViewportStateCreateInfo::default()
                        .viewport_count(1)
                        .scissor_count(1),
                )
                .dynamic_state(
                    &vk::PipelineDynamicStateCreateInfo::default()
                        .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]),
                )
                .rasterization_state(
                    &vk::PipelineRasterizationStateCreateInfo::default()
                        .polygon_mode(vk::PolygonMode::FILL)
                        .cull_mode(vk::CullModeFlags::NONE)
                        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                        .line_width(1.0),
                )
                .multisample_state(
                    &vk::PipelineMultisampleStateCreateInfo::default()
                        .rasterization_samples(vk::SampleCountFlags::TYPE_1),
                )
                .color_blend_state(
                    &vk::PipelineColorBlendStateCreateInfo::default()
                        .attachments(&[vk::PipelineColorBlendAttachmentState::default()
                            .color_write_mask(vk::ColorComponentFlags::RGBA)]),
                )
                .layout(layout)
                .render_pass(render_pass)],
            None,
        )
    }
    .expect("pipeline")[0];
    let (readback, readback_memory) = make_buffer(
        u64::from(width * height * 4),
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    );
    let command_pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(family),
            None,
        )
    }
    .expect("command pool");
    let command = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .expect("command buffer")[0];
    unsafe {
        device
            .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
            .expect("begin");
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range)],
        );
        device.cmd_begin_render_pass(
            command,
            &vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width, height },
                })
                .clear_values(&[vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                }]),
            vk::SubpassContents::INLINE,
        );
        device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.cmd_set_viewport(
            command,
            0,
            &[vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }],
        );
        for (draw, (&group, offsets)) in shape.draw_group.iter().zip(&shape.offsets).enumerate() {
            let draw_sets = [
                sets[group * 3],
                sets[group * 3 + 1],
                sets[group_count * 3],
                sets[group * 3 + 2],
            ];
            device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &draw_sets,
                offsets.as_slice(),
            );
            device.cmd_set_scissor(
                command,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D {
                        x: (draw as u32 * width / 2) as i32,
                        y: 0,
                    },
                    extent: vk::Extent2D {
                        width: width / 2,
                        height,
                    },
                }],
            );
            device.cmd_draw(command, 3, 1, 0, 0);
        }
        device.cmd_end_render_pass(command);
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range)],
        );
        device.cmd_copy_image_to_buffer(
            command,
            image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback,
            &[vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })],
        );
        device.end_command_buffer(command).expect("end");
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .expect("fence");
        device
            .queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[command])],
                fence,
            )
            .expect("submit");
        device
            .wait_for_fences(&[fence], true, u64::MAX)
            .expect("wait");
        device.destroy_fence(fence, None);
    }
    let mapped = unsafe {
        device.map_memory(
            readback_memory,
            0,
            u64::from(width * height * 4),
            vk::MemoryMapFlags::empty(),
        )
    }
    .expect("map readback") as *const u8;
    let pixels =
        unsafe { std::slice::from_raw_parts(mapped, (width * height * 4) as usize) }.to_vec();
    unsafe {
        device.unmap_memory(readback_memory);
        device.destroy_command_pool(command_pool, None);
        device.destroy_buffer(readback, None);
        device.free_memory(readback_memory, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_shader_module(module, None);
        device.destroy_descriptor_pool(pool, None);
        for held in layouts {
            device.destroy_descriptor_set_layout(held, None);
        }
        device.destroy_buffer(arena_buffer, None);
        device.free_memory(arena_memory, None);
        device.destroy_framebuffer(framebuffer, None);
        device.destroy_render_pass(render_pass, None);
        device.destroy_image_view(view, None);
        device.destroy_image(image, None);
        device.free_memory(image_memory, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
    Some(pixels)
}

#[test]
fn sa_pixel_shapes_match_the_proven_picture_on_a_device() {
    let words = super::super::shader::translate(SA_WGSL, None).expect("SA words");
    // The vertex bank carries the position scale, the
    // fragment banks the colours: the left draw's bank
    // is captured short, so its blue and alpha read the
    // zero padding; the right draw's stands whole.
    let vsa: Arc<[u8]> = Arc::from(
        [1.0f32, 0.0, 0.0, 0.0]
            .iter()
            .flat_map(|lane| lane.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let fsa_left: Arc<[u8]> = Arc::from(
        [1.0f32, 0.0]
            .iter()
            .flat_map(|lane| lane.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let fsa_right: Arc<[u8]> = Arc::from(
        [0.0f32, 1.0, 0.0, 1.0, 9.0, 9.0, 9.0, 9.0]
            .iter()
            .flat_map(|lane| lane.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    for dynamic in [true, false] {
        // Refounded: banks through the ring and dedup,
        // the clip block placed once beside them, the
        // set plan through the planner.
        let mut ring = UniformRing::default();
        let mut banks = SaBanks::new();
        let mut arena: Vec<u8> = Vec::new();
        let place = |arena: &mut Vec<u8>, bound: SaBinding, source: &Arc<[u8]>| {
            if bound.fresh {
                arena.resize((bound.binding.offset + bound.binding.range) as usize, 0);
                let at = bound.binding.offset as usize;
                write_bank(&mut arena[at..at + bound.binding.range as usize], source);
            }
            bound.binding
        };
        let v_left = banks
            .bind(&mut ring, SaStage::Vertex, 4, &vsa, limits())
            .expect("bind")
            .expect("binding");
        let v_left = place(&mut arena, v_left, &vsa);
        let f_left = banks
            .bind(&mut ring, SaStage::Fragment, 8, &fsa_left, limits())
            .expect("bind")
            .expect("binding");
        let f_left = place(&mut arena, f_left, &fsa_left);
        let clip = ring.place(112, limits().uniform_align()).expect("clip");
        arena.resize(clip.end as usize, 0);
        let clip_binding = BufferBinding {
            set: 3,
            binding: 0,
            offset: clip.offset,
            range: 112,
            kind: DescriptorKind::Uniform,
        };
        let v_right = banks
            .bind(&mut ring, SaStage::Vertex, 4, &vsa, limits())
            .expect("bind")
            .expect("binding");
        assert!(!v_right.fresh, "the vertex bank dedups across draws");
        let v_right = v_right.binding;
        let f_right = banks
            .bind(&mut ring, SaStage::Fragment, 8, &fsa_right, limits())
            .expect("bind")
            .expect("binding");
        let f_right = place(&mut arena, f_right, &fsa_right);
        let left = [v_left, f_left, clip_binding];
        let right = [v_right, f_right, clip_binding];
        let draws = [
            DrawUniforms {
                pipeline: 1,
                dynamic,
                needs_dest: false,
                bindings: &left,
            },
            DrawUniforms {
                pipeline: 1,
                dynamic,
                needs_dest: false,
                bindings: &right,
            },
        ];
        let mut planner = UniformPlanner::new();
        let plan = planner.plan(&draws, false, arena.len() as u64);
        let mine = RecordShape {
            arena: arena.clone(),
            groups: plan
                .groups
                .iter()
                .map(|group| group.bindings.clone())
                .collect(),
            draw_group: plan.draw_group.clone(),
            offsets: plan.offsets.clone(),
            dynamic,
        };

        // Proven: the same banks through the arena, the
        // same clip placement, the proven set plan.
        let mut proven_banks = ProvenBanks::new();
        let pv_left = proven_banks
            .bind(0, 4, &vsa, limits())
            .expect("bind")
            .expect("binding");
        let pf_left = proven_banks
            .bind(1, 8, &fsa_left, limits())
            .expect("bind")
            .expect("binding");
        let clip_offset = arena_reserve(&mut proven_banks.arena, 112, 256).expect("clip");
        let pv_right = proven_banks
            .bind(0, 4, &vsa, limits())
            .expect("bind")
            .expect("binding");
        let pf_right = proven_banks
            .bind(1, 8, &fsa_right, limits())
            .expect("bind")
            .expect("binding");
        assert_eq!(proven_banks.arena, arena, "dynamic {dynamic} arena bytes");
        let pclip = ProvenBufferBinding {
            set: 3,
            binding: 0,
            offset: clip_offset,
            range: 112,
            ty: vk::DescriptorType::UNIFORM_BUFFER,
        };
        let pleft = [pv_left, pf_left, pclip];
        let pright = [pv_right, pf_right, pclip];
        let proven_draws = [
            ProvenDrawBinding {
                pipeline: 1,
                dynamic,
                samplers: (0, 0),
                uniforms: &pleft,
                textures: &[],
                needs_dest: false,
            },
            ProvenDrawBinding {
                pipeline: 1,
                dynamic,
                samplers: (0, 0),
                uniforms: &pright,
                textures: &[],
                needs_dest: false,
            },
        ];
        let proven_plan = plan_scene_sets(
            &proven_draws,
            false,
            proven_banks.arena.len() as u64,
            &mut SetPlanSpares::default(),
        );
        let proven = RecordShape {
            arena: proven_banks.arena.clone(),
            groups: proven_plan
                .groups
                .iter()
                .map(|group| {
                    group
                        .bindings
                        .iter()
                        .map(|held| BufferBinding {
                            set: held.set,
                            binding: held.binding,
                            offset: held.offset,
                            range: held.range,
                            kind: match held.ty {
                                vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC => {
                                    DescriptorKind::UniformDynamic
                                }
                                _ => DescriptorKind::Uniform,
                            },
                        })
                        .collect()
                })
                .collect(),
            draw_group: proven_plan.draw_group.clone(),
            offsets: proven_plan
                .offsets
                .iter()
                .map(|offsets| DynamicOffsets {
                    values: offsets.values,
                    count: offsets.count,
                })
                .collect(),
            dynamic,
        };
        assert_eq!(mine.groups, proven.groups, "dynamic {dynamic} groups");
        assert_eq!(mine.offsets, proven.offsets, "dynamic {dynamic} offsets");

        let mine_pixels = record(&mine, &words);
        let proven_pixels = record(&proven, &words);
        match (mine_pixels, proven_pixels) {
            (Some(mine_pixels), Some(proven_pixels)) => {
                assert_eq!(mine_pixels, proven_pixels, "dynamic {dynamic} pixels");
                // Left red with zero-padded alpha, right
                // green whole: the banks the offsets name.
                assert_eq!(&mine_pixels[0..4], [255, 0, 0, 0], "dynamic {dynamic} left");
                assert_eq!(
                    &mine_pixels[16..20],
                    [0, 255, 0, 255],
                    "dynamic {dynamic} right"
                );
            }
            (None, None) => {}
            _ => panic!("one side recorded and the other did not"),
        }
    }
}

/// Speed shape, run explicitly. Synthetic: SA bank binds
/// deduped and fresh, and the set plan over a scene of
/// sharing draws, on this host only. It prices the
/// judgement, not a guest scene: no guest draw records
/// through the foundation yet, so there is no
/// old-against-new renderer speed to measure, and this
/// bench must not be read as one.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_sa_binds_and_set_plan_synthetic() {
    let bank: Arc<[u8]> = Arc::from(vec![0u8; 256]);
    let mut ring = UniformRing::default();
    let mut banks = SaBanks::new();
    let start = std::time::Instant::now();
    let mut offset = 0u64;
    for _ in 0..100_000 {
        offset = banks
            .bind(&mut ring, SaStage::Vertex, 16, &bank, limits())
            .expect("bind")
            .expect("binding")
            .binding
            .offset;
    }
    let dedup_elapsed = start.elapsed();
    assert_eq!(offset, 0);
    assert_eq!(banks.hits(), 99_999);

    let bindings = [
        BufferBinding {
            set: 0,
            binding: 0,
            offset: 0,
            range: 64,
            kind: DescriptorKind::Uniform,
        },
        BufferBinding {
            set: 1,
            binding: 0,
            offset: 256,
            range: 32,
            kind: DescriptorKind::Uniform,
        },
        BufferBinding {
            set: 3,
            binding: 0,
            offset: 512,
            range: 112,
            kind: DescriptorKind::Uniform,
        },
    ];
    let draws: Vec<DrawUniforms<'_>> = (0..256)
        .map(|_| DrawUniforms {
            pipeline: 1,
            dynamic: true,
            needs_dest: false,
            bindings: &bindings,
        })
        .collect();
    let mut planner = UniformPlanner::new();
    let start = std::time::Instant::now();
    let mut groups = 0usize;
    for _ in 0..1_000 {
        let plan = planner.plan(&draws, false, 4096);
        groups += plan.groups.len();
        planner.absorb(plan);
    }
    eprintln!(
        "sa uniforms (synthetic): dedup bind x100000 {dedup_elapsed:?}, \
         set plan 256 draws x1000 {:?}",
        start.elapsed()
    );
    assert_eq!(groups, 1_000);
}
