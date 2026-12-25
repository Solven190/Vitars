//! Shapes and details a refusal log spells: targets,
//! surfaces, descriptors and the writers crossing them.

use super::*;

/// One target's shape for a refusal detail: every field
/// a seeding or sampling judgement reads, spelled once.
pub(super) fn target_shape(target: &RttTarget) -> String {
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
pub(super) fn target_shape_key(target: &RttTarget) -> String {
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
pub(super) fn surface_shape_key(surface: &TargetSurface) -> String {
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
pub(super) fn texture_shape_key(texture: &GxmTexture) -> String {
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
pub(super) fn surface_detail(surface: &TargetSurface) -> String {
    format!(
        "[{:#x} {}x{} stride {} format {:#x} gamma {}]",
        surface.addr, surface.width, surface.height, surface.stride_px, surface.format,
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
pub(super) fn mixed_plane_detail(texture: &GxmTexture, range: u64, writers: &[ByteWriter]) -> String {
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
pub(super) fn note_mixed_depth_overlap(texture: &GxmTexture, range: u64, writers: &[ByteWriter]) {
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
pub(super) fn note_pass_refusal(
    scenes: &[RenderScene],
    index: usize,
    live: &[bool],
    class: &str,
) {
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
