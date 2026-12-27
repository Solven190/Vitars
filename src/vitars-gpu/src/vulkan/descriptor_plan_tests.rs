//! Oracle tests for descriptor set planning, moved
//! whole from the old descriptor sets file: shared
//! groups and their offsets, the pad and non-dynamic
//! fallbacks, texture-set deduplication by sampler
//! split, first-appearance order, the mixed
//! destination and shape grouping, the spares
//! recycling, and the fast-hash discipline the
//! planning maps and texture hash stand on.

use ash::vk;

use super::descriptor_plan::{
    Binding, DrawBinding, PAD_CAP, SetPlanSpares, TextureBind, plan_scene_sets, texture_set_hash,
};
use super::draw_sync::DynamicOffsets;


fn draw<'a>(
    pipeline: usize,
    dynamic: bool,
    uniforms: &'a [Binding],
    textures: &'a [TextureBind],
) -> DrawBinding<'a> {
    DrawBinding {
        pipeline,
        dynamic,
        samplers: (textures.len(), 0),
        uniforms,
        textures,
        needs_dest: false,
    }
}

fn binding(set: u32, binding: u32, offset: u64, range: u64, ty: vk::DescriptorType) -> Binding {
    Binding {
        set,
        binding,
        offset,
        range,
        ty,
    }
}

#[test]
fn shared_groups_offsets_and_counts() {
    // Uniforms arrive SA, SA, window, depth; dynamic
    // offsets must order set 0, set 1, set 3 by binding.
    let uniform = vk::DescriptorType::UNIFORM_BUFFER;
    let storage = vk::DescriptorType::STORAGE_BUFFER;
    let first = [
        binding(0, 0, 256, 64, uniform),
        binding(1, 0, 512, 32, uniform),
        binding(1, 1, 1024, 100, storage),
        binding(3, 0, 2048, 112, uniform),
    ];
    let second = [
        binding(0, 0, 4096, 64, uniform),
        binding(1, 0, 4352, 32, uniform),
        binding(1, 1, 4608, 300, storage),
        binding(3, 0, 8192, 112, uniform),
    ];
    let sampler = vk::Sampler::null();
    let textures = [TextureBind {
        binding: 0,
        texture: 7,
        sampler,
    }];
    let draws = [
        draw(3, true, &first, &textures),
        draw(3, true, &second, &textures),
        draw(3, true, &second, &[]),
    ];
    let plan = plan_scene_sets(&draws, false, 8200, &mut SetPlanSpares::default());
    assert_eq!(plan.groups.len(), 1);
    // Scene-max window range, descriptor at zero.
    assert_eq!(plan.groups[0].bindings[2].offset, 0);
    assert_eq!(plan.groups[0].bindings[2].range, 300);
    assert_eq!(
        plan.offsets[0],
        DynamicOffsets {
            values: [256, 512, 1024, 2048, 0],
            count: 4
        }
    );
    // The last depth block overhangs the arena end.
    assert_eq!(plan.arena_pad, 104);
    // One group of three sets, two texture sets.
    assert_eq!(plan.sets, 5);
    // Dynamic uniform x3, dynamic storage, one sampled
    // image and sampler from the deduplicated set.
    assert_eq!(plan.descriptors, [0, 0, 1, 1, 0, 3, 1]);
    assert_eq!(plan.writes, 4 + 2);
    assert_eq!(plan.draw_texture_set, [0, 0, 1]);
    assert_eq!((plan.fallback_groups, plan.fallback_draws), (0, 0));
}

#[test]
fn pad_and_non_dynamic_fall_back() {
    let uniform = vk::DescriptorType::UNIFORM_BUFFER;
    let arena = PAD_CAP + 8192;
    let small = [
        binding(1, 1, arena - 16, 16, uniform),
        binding(3, 0, arena - 128, 112, uniform),
    ];
    let huge = [
        binding(1, 1, 512, PAD_CAP + 4096, uniform),
        binding(3, 0, 256, 112, uniform),
    ];
    let plan = plan_scene_sets(
        &[draw(1, true, &huge, &[]), draw(1, true, &small, &[])],
        false,
        arena,
        &mut SetPlanSpares::default(),
    );
    // The small block at the arena end, bound at the
    // huge shared range, overhangs past the pad cap.
    assert_eq!(plan.arena_pad, 0);
    assert_eq!(plan.groups.len(), 2);
    assert_eq!(plan.offsets[0].count, 2);
    assert_eq!(plan.descriptors[5], 4);
    assert_eq!((plan.fallback_groups, plan.fallback_draws), (1, 2));

    let plan = plan_scene_sets(
        &[draw(1, false, &small, &[])],
        false,
        arena,
        &mut SetPlanSpares::default(),
    );
    assert_eq!(plan.offsets[0].count, 0);
    assert_eq!(plan.descriptors, [2, 0, 0, 0, 0, 0, 0]);
    assert_eq!((plan.fallback_groups, plan.fallback_draws), (1, 1));
}

#[test]
fn texture_split_and_dest_count() {
    let uniform = vk::DescriptorType::UNIFORM_BUFFER;
    let uniforms = [binding(3, 0, 0, 112, uniform)];
    let sampler = vk::Sampler::null();
    let textures = [
        TextureBind {
            binding: 0,
            texture: 1,
            sampler,
        },
        TextureBind {
            binding: 2,
            texture: 2,
            sampler,
        },
    ];
    let mut a = draw(1, true, &uniforms, &textures);
    a.samplers = (2, 0);
    a.needs_dest = true;
    let mut b = draw(2, true, &uniforms, &textures);
    b.samplers = (1, 1);
    b.needs_dest = true;
    // Same contents, different stage split: two sets.
    // Destination input attachments count per group.
    let plan = plan_scene_sets(&[a, b], true, 4096, &mut SetPlanSpares::default());
    assert_eq!(plan.texture_sets.len(), 2);
    assert_eq!(plan.descriptors[4], 2);
    assert_eq!(plan.sets, 2 * 3 + 2);
}

#[test]
fn interleaved_draws_keep_first_match_order() {
    // Pipelines and texture sets interleaved: groups
    // and representatives stay in first-appearance
    // order, and every repeat lands on its first match,
    // as the linear scans left them.
    let uniform = vk::DescriptorType::UNIFORM_BUFFER;
    let uniforms = [binding(3, 0, 0, 112, uniform)];
    let sampler = vk::Sampler::null();
    let a = [TextureBind {
        binding: 0,
        texture: 1,
        sampler,
    }];
    let b = [TextureBind {
        binding: 0,
        texture: 2,
        sampler,
    }];
    let c = [TextureBind {
        binding: 0,
        texture: 3,
        sampler,
    }];
    let draws = [
        draw(10, true, &uniforms, &a),
        draw(20, true, &uniforms, &b),
        draw(10, true, &uniforms, &c),
        draw(30, true, &uniforms, &a),
        draw(20, true, &uniforms, &b),
        draw(10, true, &uniforms, &a),
    ];
    let plan = plan_scene_sets(&draws, false, 4096, &mut SetPlanSpares::default());
    assert_eq!(
        plan.groups.iter().map(|g| g.pipeline).collect::<Vec<_>>(),
        [10, 20, 30]
    );
    assert_eq!(plan.draw_group, [0, 1, 0, 2, 1, 0]);
    assert_eq!(plan.texture_sets, [0, 1, 2]);
    assert_eq!(plan.draw_texture_set, [0, 1, 2, 0, 1, 0]);
}

#[test]
fn mixed_dest_and_shape_group_within_one_pipeline() {
    // One pipeline whose draws alternate destination
    // need: two shared groups, not a set a draw.
    let uniform = vk::DescriptorType::UNIFORM_BUFFER;
    let a = [binding(3, 0, 0, 112, uniform)];
    let b = [binding(3, 0, 4096, 112, uniform)];
    let mut draws = [
        draw(7, true, &a, &[]),
        draw(7, true, &b, &[]),
        draw(7, true, &b, &[]),
        draw(7, true, &a, &[]),
    ];
    draws[1].needs_dest = true;
    draws[3].needs_dest = true;
    let plan = plan_scene_sets(&draws, false, 8192, &mut SetPlanSpares::default());
    assert_eq!(plan.groups.len(), 2);
    assert_eq!(plan.draw_group, [0, 1, 0, 1]);
    assert!(!plan.groups[0].needs_dest && plan.groups[1].needs_dest);
    assert_eq!(
        plan.offsets[1],
        DynamicOffsets {
            values: [4096, 0, 0, 0, 0],
            count: 1
        }
    );
    assert_eq!(plan.sets, 2 * 3 + 1);
    // One dynamic uniform a group, one destination
    // sampled image on the group that reads it.
    assert_eq!(plan.descriptors, [0, 0, 1, 0, 0, 2, 0]);
    assert_eq!(plan.writes, 3);
    assert_eq!((plan.fallback_groups, plan.fallback_draws), (0, 0));

    // The same pipeline spelling two binding shapes
    // groups by shape the same way.
    let wide = [
        binding(1, 0, 0, 32, uniform),
        binding(3, 0, 256, 112, uniform),
    ];
    let draws = [
        draw(7, true, &a, &[]),
        draw(7, true, &wide, &[]),
        draw(7, true, &a, &[]),
        draw(7, true, &wide, &[]),
    ];
    let plan = plan_scene_sets(&draws, false, 8192, &mut SetPlanSpares::default());
    assert_eq!(plan.groups.len(), 2);
    assert_eq!(plan.draw_group, [0, 1, 0, 1]);
    assert_eq!(plan.groups[1].bindings.len(), 2);
}

#[test]
fn pad_overflow_group_falls_back_alone() {
    // The first pipeline's shared range overhangs past
    // the pad cap; it alone splits a set a draw while
    // the sibling pipeline stays grouped, pad and all.
    let uniform = vk::DescriptorType::UNIFORM_BUFFER;
    let arena = PAD_CAP + 8192;
    let huge = [
        binding(1, 1, 512, PAD_CAP + 4096, uniform),
        binding(3, 0, 256, 112, uniform),
    ];
    let small = [
        binding(1, 1, arena - 16, 16, uniform),
        binding(3, 0, arena - 128, 112, uniform),
    ];
    let sibling_a = [binding(3, 0, 4096, 112, uniform)];
    let sibling_b = [binding(3, 0, arena - 64, 112, uniform)];
    let draws = [
        draw(1, true, &huge, &[]),
        draw(2, true, &sibling_a, &[]),
        draw(1, true, &small, &[]),
        draw(2, true, &sibling_b, &[]),
    ];
    let plan = plan_scene_sets(&draws, false, arena, &mut SetPlanSpares::default());
    assert_eq!(plan.groups.len(), 3);
    assert_eq!(plan.draw_group, [0, 1, 2, 1]);
    // The sibling's own overhang is the scene pad.
    assert_eq!(plan.arena_pad, 48);
    // Fallback draws name exact offsets in their sets
    // and bind zero dynamically; the sibling binds its
    // offsets against the shared set at zero.
    assert_eq!(plan.groups[0].bindings[0].offset, 512);
    assert_eq!(
        plan.offsets[0],
        DynamicOffsets {
            values: [0; 5],
            count: 2
        }
    );
    assert_eq!(plan.groups[1].bindings[0].offset, 0);
    assert_eq!(
        plan.offsets[3],
        DynamicOffsets {
            values: [(arena - 64) as u32, 0, 0, 0, 0],
            count: 1
        }
    );
    assert_eq!(plan.sets, 3 * 3 + 1);
    assert_eq!(plan.descriptors[5], 5);
    assert_eq!((plan.fallback_groups, plan.fallback_draws), (1, 2));
}

#[test]
fn non_dynamic_group_does_not_unshare_the_scene() {
    // A pipeline without dynamic layouts splits a set
    // a draw; the dynamic sibling still shares.
    let uniform = vk::DescriptorType::UNIFORM_BUFFER;
    let a = [binding(3, 0, 0, 112, uniform)];
    let b = [binding(3, 0, 4096, 112, uniform)];
    let draws = [
        draw(1, false, &a, &[]),
        draw(2, true, &a, &[]),
        draw(1, false, &b, &[]),
        draw(2, true, &b, &[]),
    ];
    let plan = plan_scene_sets(&draws, false, 8192, &mut SetPlanSpares::default());
    assert_eq!(plan.groups.len(), 3);
    assert_eq!(plan.draw_group, [0, 1, 2, 1]);
    assert_eq!(plan.offsets[0].count, 0);
    assert_eq!(
        plan.offsets[3],
        DynamicOffsets {
            values: [4096, 0, 0, 0, 0],
            count: 1
        }
    );
    // Two plain uniforms, one dynamic.
    assert_eq!(plan.descriptors, [2, 0, 0, 0, 0, 1, 0]);
    assert_eq!((plan.fallback_groups, plan.fallback_draws), (1, 2));
}

/// Synthetic thousand-draw mixed scene: eight
/// pipelines alternating destination need, four
/// bindings a draw. Prints planning time and the
/// plan's sets and writes a scene.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_plan_mixed_thousand_draws() {
    let uniform = vk::DescriptorType::UNIFORM_BUFFER;
    let storage = vk::DescriptorType::STORAGE_BUFFER;
    let blocks: Vec<[Binding; 4]> = (0..1000u64)
        .map(|index| {
            let base = index * 256;
            [
                binding(0, 0, base, 64, uniform),
                binding(1, 0, base + 64, 32, uniform),
                binding(1, 1, base + 96, 100 + index % 7 * 16, storage),
                binding(3, 0, base + 128, 112, uniform),
            ]
        })
        .collect();
    let draws: Vec<DrawBinding> = blocks
        .iter()
        .enumerate()
        .map(|(index, uniforms)| DrawBinding {
            pipeline: index % 8,
            dynamic: true,
            samplers: (0, 0),
            uniforms,
            textures: &[],
            needs_dest: index / 8 % 2 == 0,
        })
        .collect();
    let arena = 1000 * 256 + 4096;
    let mut spares = SetPlanSpares::default();
    let mut groups = 0usize;
    let mut sets = 0u32;
    let mut writes = 0u32;
    for _ in 0..50 {
        let plan = plan_scene_sets(&draws, false, arena, &mut spares);
        groups = plan.groups.len();
        sets = plan.sets;
        writes = plan.writes;
        spares.absorb(plan);
    }
    let started = std::time::Instant::now();
    let rounds = 2000;
    let mut checksum = 0usize;
    for _ in 0..rounds {
        let plan = plan_scene_sets(&draws, false, arena, &mut spares);
        checksum += std::hint::black_box(plan.draw_group.len());
        spares.absorb(plan);
    }
    let per_plan = started.elapsed().as_nanos() as f64 / f64::from(rounds);
    println!(
        "plan mixed 1000 draws: {per_plan:.0} ns/plan, {groups} groups, \
         {sets} sets, {writes} writes (checksum {checksum})"
    );
}

/// The set-plan maps and the texture-set hash
/// stand on Fx, never SipHash: planning probes
/// both maps and hashes the texture set once a
/// draw - 296 draws a chain in the measured shape,
/// at least the 506-553 pipe hits a chain on the
/// phone - while a scene's sampler states probe
/// their index once a state (8 a chain measured)
/// and its depth blocks once a state and tail (64).
#[test]
fn set_plan_maps_and_texture_hash_use_fx() {
    use std::any::TypeId;
    fn type_id_of<T: 'static>(_: &T) -> TypeId {
        TypeId::of::<T>()
    }
    let spares = SetPlanSpares::default();
    let fx = TypeId::of::<std::hash::BuildHasherDefault<vitars_platform::fasthash::FxHasher>>();
    assert_eq!(
        type_id_of(spares.texture_buckets.hasher()),
        fx,
        "texture bucket map hasher"
    );
    assert_eq!(
        type_id_of(spares.group_index.hasher()),
        fx,
        "group index map hasher"
    );
    // The bucket hash itself: equal texture sets
    // hash alike under Fx, a differing texture
    // elsewhere, so buckets stay narrow and the
    // exact compare still decides a collision.
    use std::hash::{Hash, Hasher};
    let sampler = vk::Sampler::null();
    let textures = [TextureBind {
        binding: 0,
        texture: 7,
        sampler,
    }];
    let held = draw(3, true, &[], &textures);
    let mut hasher = vitars_platform::fasthash::FxHasher::default();
    held.samplers.hash(&mut hasher);
    held.textures.len().hash(&mut hasher);
    for bind in held.textures {
        use ash::vk::Handle as _;
        (bind.binding, bind.texture, bind.sampler.as_raw()).hash(&mut hasher);
    }
    assert_eq!(texture_set_hash(&held), hasher.finish());
    let other_textures = [TextureBind {
        binding: 0,
        texture: 8,
        sampler,
    }];
    assert_ne!(
        texture_set_hash(&held),
        texture_set_hash(&draw(3, true, &[], &other_textures))
    );
}

#[test]
fn spares_recycle_the_plan_buffers_cleared() {
    // A submitted plan hands its lists back cleared
    // in their own allocations, and the planning maps
    // keep their capacities, so the next scene
    // refills instead of allocating.
    let uniform = vk::DescriptorType::UNIFORM_BUFFER;
    let uniforms = [binding(3, 0, 0, 112, uniform)];
    let sampler = vk::Sampler::null();
    let textures = [TextureBind {
        binding: 0,
        texture: 1,
        sampler,
    }];
    let draws = [
        draw(10, true, &uniforms, &textures),
        draw(20, true, &uniforms, &[]),
    ];
    let mut spares = SetPlanSpares::default();
    let plan = plan_scene_sets(&draws, false, 4096, &mut spares);
    assert_eq!(plan.sets, 2 * 3 + 2);
    let offsets_ptr = plan.offsets.as_ptr();
    let groups_ptr = plan.groups.as_ptr();
    assert!(spares.texture_buckets.capacity() > 0);
    assert!(spares.group_index.capacity() > 0);
    spares.absorb(plan);
    assert!(spares.offsets.is_empty() && spares.groups.is_empty());
    assert_eq!(spares.binding_pool.len(), 2);
    let plan = plan_scene_sets(&draws, false, 4096, &mut spares);
    assert_eq!(plan.sets, 2 * 3 + 2);
    assert_eq!(plan.offsets.as_ptr(), offsets_ptr);
    assert_eq!(plan.groups.as_ptr(), groups_ptr);
    assert_eq!(plan.draw_group, [0, 1]);
}
