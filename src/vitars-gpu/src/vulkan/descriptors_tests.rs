//! Oracle tests for the descriptor layouts, the
//! pooled scene sets and the write batch: the fixed
//! set roles and their dynamic spelling, the shared
//! layout cache, the pool's reuse, rewind and
//! empty-spelling discipline on a real device, and
//! the write order and count a scene updates in
//! one call.

use ash::vk;
use ash::vk::Handle as _;

use super::descriptor_plan::{
    Binding, DrawBinding, SceneSetPlan, SetGroup, SetPlanSpares, TextureBind, plan_scene_sets,
};
use super::descriptor_scene::{SceneDescriptorPool, scene_set_lists, scene_set_writes};
use super::descriptors::{SetLayoutCache, guest_set_bindings};
use crate::vulkan::open_device_or_skip;

const VERTEX: vk::ShaderStageFlags = vk::ShaderStageFlags::VERTEX;
const FRAGMENT: vk::ShaderStageFlags = vk::ShaderStageFlags::FRAGMENT;

/// The four fixed set roles whole: vertex uniforms
/// in set 0, fragment in set 1, fragment then
/// vertex sampler pairs in set 2, the depth block
/// and destination in set 3, buffers dynamic where
/// the device carries the counts.
#[test]
fn guest_layout_roles_spell_the_four_fixed_sets() {
    let (bindings, dynamic) =
        guest_set_bindings(2, 1, 4, 0, [Some(true), Some(false)], 2, 1, true, true);
    assert!(dynamic);
    assert_eq!(
        bindings[0],
        [
            (0, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, VERTEX),
            (1, vk::DescriptorType::STORAGE_BUFFER_DYNAMIC, VERTEX),
        ]
    );
    // No fragment lanes: the window alone, uniform.
    assert_eq!(
        bindings[1],
        [(1, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, FRAGMENT)]
    );
    assert_eq!(
        bindings[2],
        [
            (0, vk::DescriptorType::SAMPLED_IMAGE, FRAGMENT),
            (1, vk::DescriptorType::SAMPLER, FRAGMENT),
            (2, vk::DescriptorType::SAMPLED_IMAGE, FRAGMENT),
            (3, vk::DescriptorType::SAMPLER, FRAGMENT),
            (4, vk::DescriptorType::SAMPLED_IMAGE, VERTEX),
            (5, vk::DescriptorType::SAMPLER, VERTEX),
        ]
    );
    assert_eq!(
        bindings[3],
        [
            (
                0,
                vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
                VERTEX | FRAGMENT
            ),
            (1, vk::DescriptorType::INPUT_ATTACHMENT, FRAGMENT),
        ]
    );
}

/// Below either dynamic count the same roles spell
/// plain buffer types and sharing refuses; empty
/// groups stay empty so set numbers never shift,
/// and a sampled destination spells sampled image.
#[test]
fn guest_layouts_fall_back_plain_and_keep_empty_sets() {
    for (uniform_dynamic, storage_dynamic) in [(1, 1), (2, 0), (0, 0)] {
        let (bindings, dynamic) = guest_set_bindings(
            uniform_dynamic,
            storage_dynamic,
            0,
            0,
            [None, Some(true)],
            0,
            0,
            true,
            false,
        );
        assert!(!dynamic);
        assert!(bindings[0].is_empty());
        assert_eq!(
            bindings[1],
            [(1, vk::DescriptorType::STORAGE_BUFFER, FRAGMENT)]
        );
        assert!(bindings[2].is_empty());
        assert_eq!(
            bindings[3],
            [
                (0, vk::DescriptorType::UNIFORM_BUFFER, VERTEX | FRAGMENT),
                (1, vk::DescriptorType::SAMPLED_IMAGE, FRAGMENT),
            ]
        );
    }
    let (bindings, _) = guest_set_bindings(8, 4, 1, 1, [None, None], 0, 0, false, false);
    assert_eq!(bindings[3].len(), 1, "no destination, no binding 1");
}

/// One binding shape, one layout: a repeated shape
/// serves the held handle and creates nothing, a
/// different shape creates its own, and the empty
/// shape is a layout like any other.
#[test]
fn set_layout_cache_shares_by_binding_shape() {
    let Some(device) = open_device_or_skip() else {
        return;
    };
    let d = device.handle();
    let mut cache = SetLayoutCache::default();
    let uniform = [(0, vk::DescriptorType::UNIFORM_BUFFER, FRAGMENT)];
    let first = cache.set_layout(d, &uniform).expect("layout creates");
    let again = cache.set_layout(d, &uniform).expect("layout serves");
    assert_eq!(first, again);
    assert_eq!(cache.len(), 1);
    let sampled = [(0, vk::DescriptorType::SAMPLED_IMAGE, FRAGMENT)];
    let other = cache.set_layout(d, &sampled).expect("layout creates");
    assert_ne!(first, other);
    let empty = cache.set_layout(d, &[]).expect("empty layout creates");
    assert_ne!(empty, vk::DescriptorSetLayout::null());
    assert_eq!(cache.len(), 3);
    cache.destroy(d);
}

/// The pooled discipline whole on a real pool:
/// allocate in layout order, hold after recording,
/// the same spelling reuses whole, an empty
/// spelling leaves the held sets standing, and a
/// different spelling rewinds the pool - the reset
/// a fence-waited recycle licenses - and allocates
/// its own, which then hold in their turn.
#[test]
fn scene_pool_reuses_holds_and_rewinds_after_the_fence() {
    let Some(device) = open_device_or_skip() else {
        return;
    };
    let d = device.handle();
    let mut layouts = SetLayoutCache::default();
    let uniform = layouts
        .set_layout(d, &[(0, vk::DescriptorType::UNIFORM_BUFFER, FRAGMENT)])
        .expect("layout creates");
    let sampled = layouts
        .set_layout(d, &[(0, vk::DescriptorType::SAMPLED_IMAGE, FRAGMENT)])
        .expect("layout creates");
    let mut pool = SceneDescriptorPool::empty();
    // Two uniform and two sampled descriptors, four
    // sets: the sizing the set plan counts in.
    pool.create(d, [2, 0, 2, 0, 0, 0, 0], 4)
        .expect("pool creates");
    let spelling = [uniform, sampled];
    let (sets, reused) = pool.allocate(d, &spelling).expect("sets allocate");
    assert_eq!(sets.len(), 2);
    assert_eq!(reused, 0);
    pool.hold(sets.clone());
    assert_eq!(pool.held(), 2);
    // An empty spelling allocates none and leaves
    // the held sets standing.
    let (none, reused) = pool.allocate(d, &[]).expect("empty allocates none");
    assert!(none.is_empty() && reused == 0);
    pool.hold(none);
    assert_eq!(pool.held(), 2);
    // The same spelling binds the held sets again.
    let (again, reused) = pool.allocate(d, &spelling).expect("sets reuse");
    assert_eq!(again, sets);
    assert_eq!(reused, 2);
    pool.hold(again);
    // A different spelling rewinds and allocates
    // its own three sets.
    let other = [sampled, uniform, uniform];
    let (fresh, reused) = pool.allocate(d, &other).expect("sets reallocate");
    assert_eq!(fresh.len(), 3);
    assert_eq!(reused, 0);
    pool.hold(fresh.clone());
    let (again, reused) = pool.allocate(d, &other).expect("sets reuse");
    assert_eq!(again, fresh);
    assert_eq!(reused, 3);
    pool.hold(again);
    pool.destroy(d);
    layouts.destroy(d);
}

/// The write batch spells group buffers and the
/// destination, texture pairs, then conversion,
/// patch, decode, seed and expand, in that order,
/// counted exact against the plan's own writes
/// plus the auxiliary writes beside them.
#[test]
fn scene_writes_spell_in_bind_order_counted_exact() {
    let uniform = vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC;
    let bindings = [
        Binding {
            set: 0,
            binding: 0,
            offset: 0,
            range: 64,
            ty: uniform,
        },
        Binding {
            set: 3,
            binding: 0,
            offset: 256,
            range: 112,
            ty: uniform,
        },
    ];
    let textures = [TextureBind {
        binding: 2,
        texture: 0,
        sampler: vk::Sampler::null(),
    }];
    let draws = [DrawBinding {
        pipeline: 0,
        dynamic: true,
        samplers: (1, 0),
        uniforms: &bindings,
        textures: &textures,
        needs_dest: true,
    }];
    let plan = plan_scene_sets(&draws, true, 4096, &mut SetPlanSpares::default());
    assert_eq!(plan.writes, 2 + 1 + 2);
    let set = |raw: u64| vk::DescriptorSet::from_raw(raw);
    let group_sets = [[set(10), set(11), set(12)]];
    let texture_sets = [set(13)];
    let buffer_infos = [vk::DescriptorBufferInfo::default(); 3];
    let image_infos = [vk::DescriptorImageInfo::default(); 1];
    let dest_info = vk::DescriptorImageInfo::default();
    let convert_infos = [vk::DescriptorImageInfo::default(); 2];
    let seed_info = vk::DescriptorImageInfo::default();
    let expand_info = vk::DescriptorImageInfo::default();
    let writes = scene_set_writes(
        true,
        |_| textures.as_slice(),
        &plan,
        &group_sets,
        &texture_sets,
        &buffer_infos,
        &image_infos,
        &dest_info,
        &[(set(20), 0, 0)],
        &convert_infos,
        &[
            (set(21), 0, vk::DescriptorType::STORAGE_BUFFER, 2),
            (set(21), 2, vk::DescriptorType::SAMPLED_IMAGE, 1),
        ],
        &[(set(22), 1)],
        Some((0, set(23))),
        &seed_info,
        Some((0, set(24), vk::Framebuffer::null())),
        &expand_info,
    );
    let spelled: Vec<(u64, u32, vk::DescriptorType)> = writes
        .iter()
        .map(|write| {
            (
                write.dst_set.as_raw(),
                write.dst_binding,
                write.descriptor_type,
            )
        })
        .collect();
    assert_eq!(
        spelled,
        [
            (10, 0, uniform),
            (12, 0, uniform),
            (12, 1, vk::DescriptorType::INPUT_ATTACHMENT),
            (13, 2, vk::DescriptorType::SAMPLED_IMAGE),
            (13, 3, vk::DescriptorType::SAMPLER),
            (20, 0, vk::DescriptorType::SAMPLED_IMAGE),
            (21, 0, vk::DescriptorType::STORAGE_BUFFER),
            (21, 2, vk::DescriptorType::SAMPLED_IMAGE),
            (22, 0, vk::DescriptorType::STORAGE_BUFFER),
            (23, 0, vk::DescriptorType::SAMPLED_IMAGE),
            (24, 0, vk::DescriptorType::SAMPLED_IMAGE),
        ]
    );
}

/// The set lists slice the allocated sets in
/// layout order: group triples, then texture sets,
/// each draw naming its group's sets around its
/// texture set.
#[test]
fn scene_set_lists_slice_groups_textures_and_draws() {
    let plan = SceneSetPlan {
        groups: vec![
            SetGroup {
                pipeline: 0,
                needs_dest: false,
                bindings: Vec::new(),
            },
            SetGroup {
                pipeline: 1,
                needs_dest: false,
                bindings: Vec::new(),
            },
        ],
        draw_group: vec![1, 0, 1],
        texture_sets: vec![0, 1],
        draw_texture_set: vec![1, 0, 1],
        offsets: Vec::new(),
        descriptors: [0; 7],
        sets: 8,
        writes: 0,
        arena_pad: 0,
        fallback_groups: 0,
        fallback_draws: 0,
    };
    let set = |raw: u64| vk::DescriptorSet::from_raw(raw);
    let sets: Vec<_> = (1..=9).map(set).collect();
    let (mut groups, mut textures, mut draws) = (Vec::new(), Vec::new(), Vec::new());
    scene_set_lists(&sets, &plan, &mut groups, &mut textures, &mut draws);
    assert_eq!(groups, [[set(1), set(2), set(3)], [set(4), set(5), set(6)]]);
    assert_eq!(textures, [set(7), set(8)]);
    assert_eq!(
        draws,
        [
            [set(4), set(5), set(8), set(6)],
            [set(1), set(2), set(7), set(3)],
            [set(4), set(5), set(8), set(6)],
        ]
    );
}
