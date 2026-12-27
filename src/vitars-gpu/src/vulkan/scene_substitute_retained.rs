//! The retained-surface answer for a binding no live
//! surface spelled: an earlier frame's image bound
//! directly, converted on the GPU, or reconstructed on
//! the CPU, in record order as live passes overlay.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::VulkanError;
use super::refusal::IneligibleReason;
use super::refusal::note_texture_refusal_keyed;
use super::scene_chain_shape::ClaimedStats;
use super::scene_chain_shape::note_materialisation;
use super::scene_convert_bind::convert_bind;
use super::scene_convert_support::ConvertSupport;
use super::scene_direct_sample::direct_sample;
use super::scene_gates::PlanResult;
use super::scene_gates::refuse;
use super::scene_overlay_cover::OverlayVerdict;
use super::scene_overlay_cover::surface_tight_intersects_descriptor;
use super::scene_overlay_seed::overlay_sample_bytes_judged;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_surface::ColourRef;
use super::scene_plan_surface::DirectBind;
use super::scene_plan_surface::DirectBinds;
use super::scene_plan_surface::GuestDecodeSpec;
use super::scene_plan_surface::GuestEncodeSpec;
use super::scene_plan_surface::SampleBind;
use super::scene_retained_targets::RetainedKey;
use super::scene_retained_targets::RetainedTargets;
use super::scene_shape_detail::texture_shape_key;
use super::scene_substitute_clone::SubstituteAction;
use super::scene_substitute_memo::SubstituteMemo;
use super::scene_target_encode::exact_target_refusal;
use std::sync::Arc;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::Texels;

/// Judge one descriptor whose guest bytes nothing wrote
/// against the retained store, pushing the direct bind a
/// direct or converted answer takes and returning the
/// action with that bind for the caller's memo. A held
/// surface no answer spells refuses whole, as the live
/// overlay's inexact claim does.
#[allow(clippy::too_many_arguments)]
pub(crate) fn substitute_retained(
    tex: &GxmTexture,
    range: u64,
    plane_shaped: bool,
    retained: &mut RetainedTargets,
    support: ConvertSupport,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    decode_ready: &mut dyn FnMut(GuestDecodeSpec) -> bool,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
    materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
    claimed: &mut ClaimedStats,
    memo: &mut SubstituteMemo,
    direct: &mut DirectBinds,
    draw_index: usize,
    vertex: bool,
    unit: u32,
) -> PlanResult<(SubstituteAction, Option<SampleBind>)> {
    let mut final_bind: Option<SampleBind> = None;
    // Failing a live overlay, the image an
    // earlier frame left there answers a
    // sample whose guest bytes nothing
    // wrote. Retained surfaces overlay in
    // record order, as live passes do.
    let held = retained.sample_overlay_keys(tex.data_addr, range);
    let action = if held.is_empty()
        || (plane_shaped && !held.iter().any(|key| key.addr == tex.data_addr))
    {
        SubstituteAction::Leave
    } else if let Some(gpu) = held.iter().enumerate().rev().find_map(|(at, key)| {
        let surface = *key;
        let gpu = retained.entries.get(key)?.reference(*key)?;
        (gpu.direct_view_ready()
            && direct_sample(tex, &surface)
            && !held[at + 1..]
                .iter()
                .any(|later| surface_tight_intersects_descriptor(tex, later)))
        .then_some(gpu)
    }) {
        final_bind = Some(SampleBind::Direct(gpu));
        direct.push(DirectBind {
            draw: draw_index,
            vertex,
            unit,
            bind: SampleBind::Direct(gpu),
        });
        SubstituteAction::Direct
    } else {
        // As live: geometry first, and only
        // surfaces the tight rows touch.
        let geometries: Vec<TargetSurface> = held.clone();
        // As live, a conversion answers
        // before any byte materialises.
        let gpus: Vec<Option<ColourRef>> = held
            .iter()
            .map(|key| {
                retained
                    .entries
                    .get(key)
                    .and_then(|entry| entry.reference(*key))
            })
            .collect();
        // The retained judgement's own verdict,
        // over the held surfaces: the conversion,
        // the exact overlay and the reconstruction
        // answer from the one spelling.
        let mut verdict = OverlayVerdict::default();
        if let Some(convert) = convert_bind(
            tex,
            &geometries,
            &gpus,
            Some(held.len() - 1),
            support,
            &mut verdict,
            convert_ready,
            decode_ready,
            encode_ready,
        ) {
            let bind = SampleBind::Convert(convert);
            memo.insert_convert(true, tex, bind.clone());
            final_bind = Some(bind.clone());
            direct.push(DirectBind {
                draw: draw_index,
                vertex,
                unit,
                bind,
            });
            SubstituteAction::Direct
        } else {
            if verdict.covers(tex, &geometries, &[]) {
                let touching: Vec<TargetSurface> = geometries
                    .iter()
                    .copied()
                    .filter(|surface| surface_tight_intersects_descriptor(tex, surface))
                    .collect();
                if held.iter().zip(&geometries).any(|(key, surface)| {
                    surface_tight_intersects_descriptor(tex, surface)
                        && retained.entries[key].cpu.is_none()
                        && retained.entries[key].gpu.is_some()
                }) {
                    note_materialisation(
                        "retained",
                        tex,
                        held.last().map_or(tex.data_addr, |key| key.addr),
                        &touching,
                        support,
                    );
                }
                let needed: Vec<RetainedKey> = held
                    .iter()
                    .zip(&geometries)
                    .filter(|(key, surface)| {
                        surface_tight_intersects_descriptor(tex, surface)
                            && retained.entries[key].cpu.is_none()
                            && retained.entries[key].reference(**key).is_some()
                    })
                    .map(|(key, _)| *key)
                    .collect();
                if !needed.is_empty() {
                    claimed.split.mat_retained += needed.len() as u64;
                    let colours: Vec<ColourRef> = needed
                        .iter()
                        .map(|key| {
                            retained.entries[key]
                                .reference(*key)
                                .expect("filtered above")
                        })
                        .collect();
                    for (key, bytes) in needed.iter().zip(materialize(&colours)?) {
                        retained.entries.get_mut(key).expect("key listed").cpu = Some(bytes);
                    }
                }
            }
            let surfaces: Vec<(TargetSurface, &[u8])> = held
                .iter()
                .map(|key| (*key, retained.entries[key].cpu.as_deref().unwrap_or(&[])))
                .collect();
            let recon_started = std::time::Instant::now();
            let reconstructed = overlay_sample_bytes_judged(tex, &surfaces, &mut verdict);
            claimed.split.recon += recon_started.elapsed();
            match reconstructed {
                Some(bytes) => {
                    claimed.split.cpu_distinct += 1;
                    let bytes = Texels::ready(bytes);
                    memo.insert_overlay(true, tex, bytes.clone());
                    SubstituteAction::Cpu(bytes)
                }
                None if plane_shaped && !held.iter().any(|key| key.addr == tex.data_addr) => {
                    SubstituteAction::Leave
                }
                None => {
                    let key = held.last().expect("held checked");
                    note_texture_refusal_keyed(
                        format!(
                            "retained inexact delta {} tex [{}] surface [{}x{} stride {} format {:#x} gamma {}]",
                            i64::from(tex.data_addr) - i64::from(key.addr),
                            texture_shape_key(tex),
                            key.width,
                            key.height,
                            key.stride_px,
                            key.format,
                            key.gamma
                        ),
                        || exact_target_refusal("retained inexact", tex, key),
                    );
                    return refuse(IneligibleReason::Texture);
                }
            }
        }
    };
    Ok((action, final_bind))
}
