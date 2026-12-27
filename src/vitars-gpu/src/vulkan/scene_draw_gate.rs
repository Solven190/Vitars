//! The gates one draw passes before any planning,
//! the store-window refusal's detail spelling, the
//! dummy-bind counter and the dummy texture an
//! unbound sampler unit binds. Recorded split of
//! `scene.rs` (the restructure's sub-plan slice,
//! `docs/vulkan-restructure.md`, gate 3).

use std::sync::Arc;

use ash::vk;
use vitars_platform::gpu::{GxmDraw, GxpRecompile};

use super::Device;
use super::IneligibleReason;
use super::scene_gates::{PlanResult, refuse_detail, refuse_detail_keyed};
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_shape::whole_index_count;
use super::scene_plan_texture::{PlannedCopy, PlannedTexture};
use super::translate::primitive_topology;

/// `Ok(None)` where the draw assembles no whole
/// primitive and planning skips it; a refusal where its
/// primitive family or fragment store windows have no
/// exact spelling here.
pub(crate) fn draw_gate(draw: &GxmDraw, gxp: &GxpRecompile) -> PlanResult<Option<()>> {
    if primitive_topology(gxp.primitive).is_none() {
        return refuse_detail(
            IneligibleReason::Primitive,
            format!("primitive {:#x}", gxp.primitive),
        );
    }
    // A draw assembling no whole primitive rasterises,
    // samples and stores nothing, whatever its state:
    // skip it before every gate below can refuse it.
    if whole_index_count(draw) == Some(0) {
        return Ok(None);
    }
    if !gxp.frag_store_windows.is_empty() {
        // The linked spec resolves from the fragment
        // blob alone, as the capture resolved it, so
        // the refusal names both counts and the values
        // a mirror would validate without linking first
        // and changing which family refuses. No mirror
        // exists on this path yet; every class refuses.
        let linked = vitars_shader::store_windows_for_fragment_blob(&gxp.fprog);
        let (key, detail) = store_window_detail(&gxp.frag_store_windows, &linked);
        return refuse_detail_keyed(IneligibleReason::StoreWindow, key, || detail);
    }
    Ok(Some(()))
}

/// length and word alignment, the linked lengths, and
/// the captured union span a mirror would cover. The
/// class is the validation a mirror would run first -
/// count, address, alignment, length, in that order - or
/// `valid-no-mirror` where every check passes and only
/// the mirror itself is missing here. Every class still
/// refuses: no mirror is faked. Listings cap at eight
/// windows; counts and the union stay whole.
pub(crate) fn store_window_detail(
    captured: &[(u32, Arc<[u8]>)],
    linked: &[vitars_shader::module::MemWindow],
) -> (String, String) {
    let class = if captured.len() != linked.len() {
        "count-mismatch"
    } else if captured.iter().any(|(addr, _)| *addr == 0) {
        "addr-zero"
    } else if captured
        .iter()
        .any(|(addr, bytes)| addr % 4 != 0 || bytes.len() % 4 != 0)
    {
        "unaligned"
    } else if captured
        .iter()
        .zip(linked)
        .any(|((_, bytes), spec)| bytes.len() != spec.bytes as usize)
    {
        "length-mismatch"
    } else {
        "valid-no-mirror"
    };
    let (union, span) = if captured.is_empty() {
        ("none".to_string(), 0)
    } else {
        let lo = captured
            .iter()
            .map(|(addr, _)| u64::from(*addr))
            .min()
            .unwrap_or(0);
        let hi = captured
            .iter()
            .map(|(addr, bytes)| u64::from(*addr) + bytes.len() as u64)
            .max()
            .unwrap_or(0);
        (format!("{lo:#x}..{hi:#x}"), hi - lo)
    };
    let lens: Vec<String> = captured
        .iter()
        .take(8)
        .map(|(_, bytes)| bytes.len().to_string())
        .collect();
    let mods: Vec<String> = captured
        .iter()
        .take(8)
        .map(|(addr, bytes)| format!("({},{})", addr % 4, bytes.len() % 4))
        .collect();
    let linked_bytes: Vec<String> = linked
        .iter()
        .take(8)
        .map(|spec| spec.bytes.to_string())
        .collect();
    let windows: Vec<String> = captured
        .iter()
        .take(8)
        .map(|(addr, bytes)| {
            format!(
                "{addr:#x}+{} a4 {} l4 {}",
                bytes.len(),
                addr % 4,
                bytes.len() % 4
            )
        })
        .collect();
    let key = format!(
        "store windows class {} captured {} linked {} lens [{}] mods [{}] linked_bytes [{}] span {}",
        class,
        captured.len(),
        linked.len(),
        lens.join(" "),
        mods.join(" "),
        linked_bytes.join(" "),
        span
    );
    let detail = format!(
        "store windows class {} captured {} linked {} union {} span {} windows [{}] linked_bytes [{}]",
        class,
        captured.len(),
        linked.len(),
        union,
        span,
        windows.join(" "),
        linked_bytes.join(" ")
    );
    (key, detail)
}

/// Dummy texture binds since process start: a counter
/// nothing evicts, so a sampled diagnostic chain names
/// how many silent-zero binds it paid even where the
/// once-per-unit log line fell outside the excerpt.
static DUMMY_BINDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn note_dummy_bind() -> u64 {
    DUMMY_BINDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

pub(crate) fn dummy_binds_total() -> u64 {
    DUMMY_BINDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether `format` can be sampled with linear filtering
/// on this device.
pub(crate) fn linear_filter_supported(device: &Device, format: vk::Format) -> bool {
    device
        .format_features(format)
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
}

/// Plan the 1x1 zero texel an unbound sampler unit binds,
/// six layers deep for a cube unit, deduplicated by shape
/// within the scene.
pub(crate) fn plan_dummy_texture(planned: &mut PlannedScene, cube: bool) -> PlanResult<usize> {
    if let Some(index) = planned.textures.iter().position(|texture| {
        texture.cube == cube
            && texture.width == 1
            && texture.height == 1
            && texture.source_len == 4
            && texture.source_id.is_none()
            && texture.cache_key.is_none()
            && texture.cached.is_none()
            && texture.depth_sample.is_none()
            && texture.colour_sample.is_none()
    }) {
        return Ok(index);
    }
    let layers = if cube { 6 } else { 1 };
    let mut copies = Vec::with_capacity(layers as usize);
    for layer in 0..layers {
        let offset = planned.staging_push(&[0; 4], 4)?;
        copies.push(PlannedCopy {
            offset,
            width: 1,
            height: 1,
            level: 0,
            layer,
        });
    }
    let index = planned.textures.len();
    planned.textures.push(PlannedTexture {
        width: 1,
        height: 1,
        levels: 1,
        layers,
        cube,
        format: vk::Format::R8G8B8A8_UNORM,
        source_len: 4,
        source_id: None,
        copies,
        depth_sample: None,
        colour_sample: None,
        cache_key: None,
        cached: None,
        direct: false,
        linear_proven: false,
        upload_bytes: 0,
        generate_mips: false,
    });
    Ok(index)
}
