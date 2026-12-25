//! The retained-surface answer for a binding no live
//! surface spelled: an earlier frame's image bound
//! directly, converted on the GPU, or reconstructed on
//! the CPU, in record order as live passes overlay.

use super::*;

/// Judge one descriptor whose guest bytes nothing wrote
/// against the retained store, pushing the direct bind a
/// direct or converted answer takes and returning the
/// action with that bind for the caller's memo. A held
/// surface no answer spells refuses whole, as the live
/// overlay's inexact claim does.
#[allow(clippy::too_many_arguments)]
pub(super) fn substitute_retained(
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
    convert_memo: &mut vitars_platform::fasthash::FxHashMap<[u64; 12], SampleBind>,
    overlay_memo: &mut vitars_platform::fasthash::FxHashMap<[u64; 12], Texels>,
    overlay_key: &dyn Fn(bool, &GxmTexture) -> [u64; 12],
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
    let action =
        if held.is_empty()
            || (plane_shaped && !held.iter().any(|key| key.0 == tex.data_addr))
        {
            SubstituteAction::Leave
        } else if let Some(gpu) =
            held.iter().enumerate().rev().find_map(|(at, key)| {
                let surface = TargetSurface {
                    addr: key.0,
                    width: key.1,
                    height: key.2,
                    stride_px: key.3,
                    format: key.4,
                    gamma: key.5,
                };
                let gpu = retained.images.get(key)?.reference(*key)?;
                (gpu.direct_view_ready()
                    && direct_sample(tex, &surface)
                    && !held[at + 1..].iter().any(|later| {
                        surface_tight_intersects_descriptor(
                            tex,
                            &TargetSurface {
                                addr: later.0,
                                width: later.1,
                                height: later.2,
                                stride_px: later.3,
                                format: later.4,
                                gamma: later.5,
                            },
                        )
                    }))
                .then_some(gpu)
            })
        {
            final_bind = Some(SampleBind::Direct(gpu));
            direct.push((
                draw_index,
                vertex,
                unit,
                SampleBind::Direct(gpu),
            ));
            SubstituteAction::Direct
        } else {
            // As live: geometry first, and only
            // surfaces the tight rows touch.
            let geometries: Vec<TargetSurface> = held
                .iter()
                .map(|key| TargetSurface {
                    addr: key.0,
                    width: key.1,
                    height: key.2,
                    stride_px: key.3,
                    format: key.4,
                    gamma: key.5,
                })
                .collect();
            // As live, a conversion answers
            // before any byte materialises.
            let gpus: Vec<Option<ColourRef>> = held
                .iter()
                .map(|key| {
                    retained
                        .images
                        .get(key)
                        .and_then(|entry| entry.reference(*key))
                })
                .collect();
            if let Some(convert) = convert_bind(
                tex,
                &geometries,
                &gpus,
                Some(held.len() - 1),
                support,
                convert_ready,
                decode_ready,
                encode_ready,
            ) {
                let bind = SampleBind::Convert(convert);
                convert_memo.insert(overlay_key(true, tex), bind.clone());
                final_bind = Some(bind.clone());
                direct.push((draw_index, vertex, unit, bind));
                SubstituteAction::Direct
            } else {
                if exact_overlay_sample(tex, &geometries) {
                    let touching: Vec<TargetSurface> = geometries
                        .iter()
                        .copied()
                        .filter(|surface| {
                            surface_tight_intersects_descriptor(tex, surface)
                        })
                        .collect();
                    if held.iter().zip(&geometries).any(|(key, surface)| {
                        surface_tight_intersects_descriptor(tex, surface)
                            && retained.images[key].cpu.is_none()
                            && retained.images[key].gpu.is_some()
                    }) {
                        note_materialisation(
                            "retained",
                            tex,
                            held.last().map_or(tex.data_addr, |key| key.0),
                            &touching,
                            support,
                        );
                    }
                    let needed: Vec<RetainedKey> = held
                        .iter()
                        .zip(&geometries)
                        .filter(|(key, surface)| {
                            surface_tight_intersects_descriptor(tex, surface)
                                && retained.images[key].cpu.is_none()
                                && retained.images[key]
                                    .reference(**key)
                                    .is_some()
                        })
                        .map(|(key, _)| *key)
                        .collect();
                    if !needed.is_empty() {
                        claimed.split.mat_retained += needed.len() as u64;
                        let colours: Vec<ColourRef> = needed
                            .iter()
                            .map(|key| {
                                retained.images[key]
                                    .reference(*key)
                                    .expect("filtered above")
                            })
                            .collect();
                        for (key, bytes) in
                            needed.iter().zip(materialize(&colours)?)
                        {
                            retained
                                .images
                                .get_mut(key)
                                .expect("key listed")
                                .cpu = Some(bytes);
                        }
                    }
                }
                let surfaces: Vec<(TargetSurface, &[u8])> = held
                    .iter()
                    .map(|key| {
                        (
                            TargetSurface {
                                addr: key.0,
                                width: key.1,
                                height: key.2,
                                stride_px: key.3,
                                format: key.4,
                                gamma: key.5,
                            },
                            retained.images[key].cpu.as_deref().unwrap_or(&[]),
                        )
                    })
                    .collect();
                let recon_started = std::time::Instant::now();
                let reconstructed = overlay_sample_bytes(tex, &surfaces);
                claimed.split.recon += recon_started.elapsed();
                match reconstructed {
                    Some(bytes) => {
                        claimed.split.cpu_distinct += 1;
                        let bytes = Texels::ready(bytes);
                        overlay_memo.insert(overlay_key(true, tex), bytes.clone());
                        SubstituteAction::Cpu(bytes)
                    }
                    None if plane_shaped
                        && !held.iter().any(|key| key.0 == tex.data_addr) =>
                    {
                        SubstituteAction::Leave
                    }
                    None => {
                        let key = held.last().expect("held checked");
                        note_texture_refusal_keyed(
                            format!(
                                "retained inexact delta {} tex [{}] surface [{}x{} stride {} format {:#x} gamma {}]",
                                i64::from(tex.data_addr) - i64::from(key.0),
                                texture_shape_key(tex),
                                key.1,
                                key.2,
                                key.3,
                                key.4,
                                key.5
                            ),
                            || {
                                exact_target_refusal(
                                    "retained inexact",
                                    tex,
                                    key.0,
                                    key.1,
                                    key.2,
                                    key.3,
                                    key.4,
                                    key.5,
                                )
                            },
                        );
                        return refuse(IneligibleReason::Texture);
                    }
                }
            }
        };
    Ok((action, final_bind))
}
