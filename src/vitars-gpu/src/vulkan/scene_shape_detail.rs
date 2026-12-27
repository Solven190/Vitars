//! The shape spellings a refusal log names, and the once-only diagnostic notes. Recorded split of `refusal.rs` (the restructure's texture sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::refusal::IneligibleReason;
use super::scene_mixed_overlay::ByteWriter;
use super::scene_overlay_cover::descriptor_tight_intersects_range;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::draw_is_effective;
use super::surface_cache::ranges_overlap;
use super::translate::ColourKind;
use std::collections::HashSet;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::RenderScene;
use vitars_platform::gpu::RttTarget;

/// One target's shape for a refusal detail: every field
/// a seeding or sampling judgement reads, spelled once.
pub(crate) fn target_shape(target: &RttTarget) -> String {
    format!(
        "{:#x} {}x{} stride {} format {:#x} gamma {} msaa {}/{} kind {:?} guest_bpp {:?}",
        target.data_addr,
        target.width,
        target.height,
        target.stride_px,
        target.format,
        target.gamma,
        target.multisample,
        target.msaa_downscale,
        ColourKind::of(target),
        crate::gpu_state::gxm_color_bytes_per_pixel(target.format)
    )
}

/// A target's shape without its address: the dedup key
/// a refusal detail carrying addresses keys on, so a
/// new allocation spelling one refusal cannot spend
/// the log cap again.
pub(crate) fn target_shape_key(target: &RttTarget) -> String {
    format!(
        "{}x{} stride {} format {:#x} gamma {} msaa {}/{} kind {:?} guest_bpp {:?}",
        target.width,
        target.height,
        target.stride_px,
        target.format,
        target.gamma,
        target.multisample,
        target.msaa_downscale,
        ColourKind::of(target),
        crate::gpu_state::gxm_color_bytes_per_pixel(target.format)
    )
}

/// A surface's shape without its address, for a dedup key.
pub(crate) fn surface_shape_key(surface: &TargetSurface) -> String {
    format!(
        "{}x{} stride {} format {:#x} gamma {}",
        surface.width, surface.height, surface.stride_px, surface.format, surface.gamma
    )
}

/// The overlay's shapes without addresses, for a dedup key.
fn overlay_key(scenes: &[RenderScene], live: &[bool]) -> String {
    let surfaces: Vec<String> = scenes
        .iter()
        .zip(live)
        .filter_map(|(scene, live)| {
            scene
                .target
                .as_ref()
                .map(|target| format!("[{} live {}]", target_shape_key(target), live))
        })
        .collect();
    format!("[{}]", surfaces.join(" "))
}

/// A descriptor's shape without its address, for a dedup key.
pub(crate) fn texture_shape_key(texture: &GxmTexture) -> String {
    format!(
        "{}x{} faces {} levels {} format {:#x} swizzle {:#x} row {} gamma {} unwritten {} texel {:?}",
        texture.width,
        texture.height,
        texture.faces,
        texture.levels,
        texture.base_format,
        texture.swizzle,
        texture.row_bytes,
        texture.gamma,
        texture.guest_bytes_unwritten,
        texture.texel
    )
}

/// A surface whole, address included, for a refusal
/// detail: the claimer a folded refusal used to leave
/// unnamed, so the log says which surface claimed the
/// descriptor and at what delta.
pub(crate) fn surface_detail(surface: &TargetSurface) -> String {
    format!(
        "[{:#x} {}x{} stride {} format {:#x} gamma {}]",
        surface.addr,
        surface.width,
        surface.height,
        surface.stride_px,
        surface.format,
        surface.gamma
    )
}

/// The plane writers a descriptor's tight rows cross, in
/// detail: each range whole with its delta from the
/// descriptor, and the writer behind it where one is
/// retained - depth and stencil addresses, extent,
/// stride, guest format and layout - or that none is,
/// which is itself the refusal's cause. Formatted only
/// where a refusal's dedup key is new.
pub(crate) fn mixed_plane_detail(
    texture: &GxmTexture,
    range: u64,
    writers: &[ByteWriter],
) -> String {
    let mut named: Vec<String> = Vec::new();
    let mut total = 0usize;
    for writer in writers {
        let ByteWriter::Plane {
            ranges,
            writer: plane,
        } = writer
        else {
            continue;
        };
        for &(addr, bytes) in ranges {
            if !ranges_overlap(texture.data_addr, range, addr, bytes)
                || !descriptor_tight_intersects_range(texture, addr, bytes)
            {
                continue;
            }
            total += 1;
            if named.len() < 4 {
                let writer = match plane {
                    Some(plane) => format!(
                        "writer depth {:#x} stencil {:#x} {}x{} stride {} format {:#x} layout {:?}",
                        plane.depth_addr,
                        plane.stencil_addr,
                        plane.width,
                        plane.height,
                        plane.stride_samples,
                        plane.guest_format,
                        plane.layout
                    ),
                    None => "writer none".to_string(),
                };
                named.push(format!(
                    "[range {:#x}+{} delta {} {}]",
                    addr,
                    bytes,
                    i64::from(texture.data_addr) - i64::from(addr),
                    writer
                ));
            }
        }
    }
    format!("planes {total} [{}]", named.join(" "))
}

/// Name a mixed depth overlap refusal whole: the
/// descriptor, and every plane range its tight rows
/// cross. The dedup key carries the first crossing
/// range's size and whether a writer is retained, so
/// an injectable crossing and an unretained one log
/// apart; addresses ride the detail alone.
pub(crate) fn note_mixed_depth_overlap(texture: &GxmTexture, range: u64, writers: &[ByteWriter]) {
    let first = writers.iter().find_map(|writer| match writer {
        ByteWriter::Plane {
            ranges,
            writer: plane,
        } => ranges
            .iter()
            .find(|&&(addr, bytes)| {
                ranges_overlap(texture.data_addr, range, addr, bytes)
                    && descriptor_tight_intersects_range(texture, addr, bytes)
            })
            .map(|&(_, bytes)| (bytes, plane.is_some())),
        ByteWriter::Colour(_) => None,
    });
    let (plane_bytes, injectable) = first.unwrap_or((0, false));
    note_texture_refusal_keyed(
        format!(
            "mixed depth overlap tex [{}] plane-bytes {} injectable {}",
            texture_shape_key(texture),
            plane_bytes,
            injectable
        ),
        || {
            format!(
                "mixed depth overlap tex {:#x} {}x{} format {:#x} row {} unwritten {} writers {} {}",
                texture.data_addr,
                texture.width,
                texture.height,
                texture.base_format,
                texture.row_bytes,
                texture.guest_bytes_unwritten,
                writers.len(),
                mixed_plane_detail(texture, range, writers)
            )
        },
    );
}

/// A pass the chain cannot skip exactly, in detail, once
/// per distinct shape: its class, draw and effective-draw
/// counts, the depth hand-off it names, and its target
/// whole, so one log says which side effect skipping
/// would have lost.
pub(crate) fn note_pass_refusal(scenes: &[RenderScene], index: usize, live: &[bool], class: &str) {
    let scene = &scenes[index];
    let effective = scene
        .draws
        .iter()
        .filter(|draw| draw_is_effective(draw))
        .count();
    let target_key = scene
        .target
        .as_ref()
        .map_or_else(|| "none".to_string(), target_shape_key);
    note_refusal_keyed(
        IneligibleReason::ChainShape,
        format!(
            "chain pass class {} draws {} effective {} depth_named {} stencil_named {} zls {:#x} target [{}] overlay {}",
            class,
            scene.draws.len(),
            effective,
            scene.depth_addr != 0,
            scene.stencil_addr != 0,
            scene.zls_control,
            target_key,
            overlay_key(&scenes[..index], live)
        ),
        || {
            let target = scene
                .target
                .as_ref()
                .map_or_else(|| "none".to_string(), target_shape);
            format!(
                "chain pass scene {}/{} class {} draws {} effective {} depth {:#x} load {:#x} stencil {:#x} zls {:#x} target [{}] overlay {}",
                index,
                scenes.len(),
                class,
                scene.draws.len(),
                effective,
                scene.depth_addr,
                scene.depth_load_addr,
                scene.stencil_addr,
                scene.zls_control,
                target,
                overlay_summary(&scenes[..index], live)
            )
        },
    );
}

use super::refusal::{note_refusal_keyed, note_texture_refusal_keyed};

/// Name one diagnostic detail in the log, once per
/// distinct detail, capped as the refusal set is: a
/// shape a chain keeps paying for - a materialisation, a
/// conversion the device cannot carry - is named whole
/// the first time and never floods the log after.
pub(crate) fn note_once(detail: String) {
    note_once_keyed(detail.clone(), || detail);
}

/// As [`note_once`], deduped on `key` alone, the detail
/// formatting only where the key is new.
pub(crate) fn note_once_keyed(key: String, detail: impl FnOnce() -> String) {
    use std::sync::Mutex;
    static LOGGED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let mut logged = LOGGED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let logged = logged.get_or_insert_with(HashSet::new);
    if logged.len() < 512 && logged.insert(key) {
        tracing::info!(target: "vitars::gxm", "gxm vulkan: {}", detail());
    }
}

/// Name one diagnostic on an eligible path, once per
/// process per `bit`: the steady path pays one atomic
/// read, formatting and locking nothing, where a
/// shape-keyed set would format its key and take its
/// lock every pass of every frame. Bits are assigned
/// by the callers that share this word.
pub(crate) fn note_once_bit(bit: u32, detail: impl FnOnce() -> String) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let mask = 1u64 << (bit % 64);
    if LOGGED.fetch_or(mask, Ordering::Relaxed) & mask == 0 {
        tracing::info!(target: "vitars::gxm", "gxm vulkan: {}", detail());
    }
}

/// The earlier surfaces an overlay judgement weighed, in
/// pass order with their standing, for a refusal log: the
/// latest claiming target alone no longer says why a
/// descriptor the overlay cannot cover refused.
pub(crate) fn overlay_summary(scenes: &[RenderScene], live: &[bool]) -> String {
    let surfaces: Vec<String> = scenes
        .iter()
        .zip(live)
        .filter_map(|(scene, live)| {
            scene.target.as_ref().map(|target| {
                format!(
                    "[{:#x} {}x{} stride {} format {:#x} gamma {} live {}]",
                    target.data_addr,
                    target.width,
                    target.height,
                    target.stride_px,
                    target.format,
                    target.gamma,
                    live
                )
            })
        })
        .collect();
    format!("[{}]", surfaces.join(" "))
}
