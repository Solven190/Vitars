//! Sampled per-scene surface statistics: the black-frame diagnostic.
//!
//! A chain that presents black with no refusal leaves one question
//! no timing line answers: which pass first held zero. With `VITARS_SURFACE_STATS=1`, every
//! thirtieth submitted chain therefore reads every pass back (the
//! readback machinery the final and small writebacks already use),
//! and the finish logs, per scene, how many sampled texels carry
//! any colour and each channel's min/max/mean, beside the draw
//! state of the non-final scenes. The first scene whose stats are
//! zero while its predecessor's are not is where the picture dies;
//! a scene zero from the start names its own draws, whose blend,
//! depth, stencil, cull, bindings and shader identity are logged
//! with it. The diagnostic bytes are cleared before commit, so
//! writeback selection and the presented final image see exactly
//! the chain an unsampled frame would have produced; the only cost
//! is one chain in thirty paying its passes' readback copies and a
//! bounded sample scan, which is why it is off unless asked for.

use super::*;

/// Chains between sampled diagnostics.
pub(super) const SURFACE_STATS_EVERY: u64 = 30;
/// Texels sampled per scene at most: a strided subset, so the scan
/// is bounded whatever the surface extent.
const MAX_SAMPLED_TEXELS: u64 = 32_768;
/// Scenes logged per sampled chain.
const MAX_LOGGED_SCENES: usize = 16;
/// Draw-state lines logged per non-final scene.
const MAX_LOGGED_DRAWS: usize = 6;
/// Texture bindings named per draw line.
const MAX_LOGGED_BINDINGS: usize = 8;

/// What one sampled chain carries to its finish: the readbacks the
/// chain would have made without the diagnostic (so its bytes can
/// be handed back), and the non-final scenes' draw states, captured
/// at submission while the scenes are in hand.
pub(super) struct ChainSurfaceDiag {
    pub(super) chain: u64,
    pub(super) readbacks: Vec<bool>,
    pub(super) draw_lines: Vec<String>,
    /// Per-scene substitution verdicts, collected as each
    /// scene substitutes: which bindings bound directly,
    /// converted, reconstructed on the CPU, or were left
    /// to the guest bytes / depth conversion.
    pub(super) verdict_lines: Vec<String>,
    /// Dummy binds counted before this chain, so the
    /// finish names this chain's own dummy total.
    pub(super) dummy_start: u64,
}

/// One surface's sampled channel statistics.
#[derive(Debug, PartialEq)]
pub(super) struct SurfaceStats {
    pub(super) texels: u64,
    pub(super) sampled: u64,
    /// Sampled texels with any of R/G/B non-zero: the black test.
    pub(super) nonzero_rgb: u64,
    pub(super) nonzero_alpha: u64,
    pub(super) min: [f64; 4],
    pub(super) max: [f64; 4],
    pub(super) mean: [f64; 4],
    /// Sampled channel values that were NaN or infinite (float
    /// surfaces only): a poisoned intermediate reads black through
    /// some composites and white through others, so it is named.
    pub(super) non_finite: u64,
}

/// Sample `bytes` (tight rows of `kind` texels) on a stride that
/// bounds the scan, and summarise each channel. Byte kinds report
/// 0..=1, the float kind its stored values, and raw64 its two words
/// in the first two channels (the rest zero): for raw64 only the
/// nonzero counts are meaningful, which is the question asked.
pub(super) fn surface_stats(bytes: &[u8], kind: ColourKind, width: u32, height: u32) -> SurfaceStats {
    let texels = (width as u64).saturating_mul(height as u64);
    let bpt = kind.bytes_per_texel();
    let whole = (bytes.len() / bpt) as u64;
    let available = texels.min(whole);
    let stride = available.div_ceil(MAX_SAMPLED_TEXELS).max(1);
    let mut stats = SurfaceStats {
        texels,
        sampled: 0,
        nonzero_rgb: 0,
        nonzero_alpha: 0,
        min: [f64::INFINITY; 4],
        max: [f64::NEG_INFINITY; 4],
        mean: [0.0; 4],
        non_finite: 0,
    };
    let mut index = 0u64;
    while index < available {
        let at = (index as usize) * bpt;
        let texel = &bytes[at..at + bpt];
        let channels: [f64; 4] = match kind {
            ColourKind::Unorm8 | ColourKind::Srgb8 => [
                f64::from(texel[0]) / 255.0,
                f64::from(texel[1]) / 255.0,
                f64::from(texel[2]) / 255.0,
                f64::from(texel[3]) / 255.0,
            ],
            ColourKind::Float16 => {
                let half = |lane: usize| {
                    f64::from(vitars_platform::gpu::half_to_f32(u16::from_le_bytes([
                        texel[lane * 2],
                        texel[lane * 2 + 1],
                    ])))
                };
                [half(0), half(1), half(2), half(3)]
            }
            ColourKind::Raw64 => [
                f64::from(u32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]])),
                f64::from(u32::from_le_bytes([texel[4], texel[5], texel[6], texel[7]])),
                0.0,
                0.0,
            ],
        };
        stats.sampled += 1;
        if channels[..3].iter().any(|value| *value != 0.0) {
            stats.nonzero_rgb += 1;
        }
        if channels[3] != 0.0 {
            stats.nonzero_alpha += 1;
        }
        for (lane, value) in channels.iter().enumerate() {
            if value.is_finite() {
                stats.min[lane] = stats.min[lane].min(*value);
                stats.max[lane] = stats.max[lane].max(*value);
                stats.mean[lane] += value;
            } else {
                stats.non_finite += 1;
            }
        }
        index += stride;
    }
    if stats.sampled > 0 {
        for lane in 0..4 {
            stats.mean[lane] /= stats.sampled as f64;
            if !stats.min[lane].is_finite() {
                stats.min[lane] = 0.0;
                stats.max[lane] = 0.0;
            }
        }
    } else {
        stats.min = [0.0; 4];
        stats.max = [0.0; 4];
    }
    stats
}

/// A shader pair's short identity: FNV-1a over both containers, so
/// two draws of one pair name alike across scenes and frames
/// without logging the containers. Sampled chains only, capped
/// draws only, so the hash cost is bounded with the rest.
fn pair_id(vprog: &[u8], fprog: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in vprog.iter().chain(fprog) {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The draw-state lines for one sampled chain's non-final scenes:
/// blend, depth, stencil, cull, bindings and shader identity per
/// draw, capped per scene with the remainder counted. The final
/// scene is the composite already audited innocent; the upstream
/// scenes are where a zero surface is made.
pub(super) fn chain_draw_lines(scenes: &[RenderScene]) -> Vec<String> {
    let mut lines = Vec::new();
    let non_final = scenes.len().saturating_sub(1).min(MAX_LOGGED_SCENES);
    for (scene_index, scene) in scenes[..non_final].iter().enumerate() {
        // The scene's own surfaces: a depth or stencil
        // store aliasing a colour surface is named here
        // beside the draws it could supersede.
        lines.push(format!(
            "scene {scene_index} header: target {} depth {:#x} stencil {:#x} depth-load {:#x} zls {:#x} draws {}",
            scene.target.as_ref().map_or_else(
                || "none".to_string(),
                |target| format!(
                    "{:#x} {}x{} fmt {:#x} gamma {}",
                    target.data_addr,
                    target.width,
                    target.height,
                    target.format,
                    target.gamma
                )
            ),
            scene.depth_addr,
            scene.stencil_addr,
            scene.depth_load_addr,
            scene.zls_control,
            scene.draws.len()
        ));
        for (draw_index, draw) in scene.draws.iter().take(MAX_LOGGED_DRAWS).enumerate() {
            let Some(gxp) = draw.gxp.as_ref() else {
                lines.push(format!(
                    "scene {scene_index} draw {draw_index}: no guest shader (fixed-function) indices {}",
                    draw.index_count
                ));
                continue;
            };
            let bindings = |textures: &[GxpTex]| {
                let named: Vec<String> = textures
                    .iter()
                    .take(MAX_LOGGED_BINDINGS)
                    .map(|bound| {
                        format!(
                            "u{}@{:#x} {}x{} fmt {:#x} swizzle {:#x} row {} gamma {} unwritten {} filter {}/{}/{} texel {:?}",
                            bound.unit,
                            bound.tex.data_addr,
                            bound.tex.width,
                            bound.tex.height,
                            bound.tex.base_format,
                            bound.tex.swizzle,
                            bound.tex.row_bytes,
                            bound.tex.gamma,
                            bound.tex.guest_bytes_unwritten,
                            bound.tex.min_filter_linear,
                            bound.tex.mag_filter_linear,
                            bound.tex.mip_filter,
                            bound.tex.texel
                        )
                    })
                    .collect();
                if textures.len() > MAX_LOGGED_BINDINGS {
                    format!(
                        "{} +{} more",
                        named.join(","),
                        textures.len() - MAX_LOGGED_BINDINGS
                    )
                } else {
                    named.join(",")
                }
            };
            let sa_lanes = |bytes: &[u8]| {
                let lanes: Vec<u32> = bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let nonzero = lanes.iter().filter(|lane| **lane != 0).count();
                format!(
                    "{nonzero}/{} first{:x?}",
                    lanes.len(),
                    &lanes[..lanes.len().min(4)]
                )
            };
            // Declared sampler units (arrays expanded) and
            // the texture-control table a SMP resolves
            // through, per stage: a linked unit neither
            // names is the dummy-bind shape, named here
            // beside the captured bindings.
            let declared = |blob: &[u8]| {
                vitars_shader::Program::parse(blob).map_or_else(
                    |_| "unparsed".to_string(),
                    |program| {
                        let units: Vec<String> = program
                            .parameters
                            .iter()
                            .filter(|param| {
                                param.category == vitars_shader::ParamCategory::Sampler
                                    && param.resource_index >= 0
                            })
                            .flat_map(|param| {
                                (0..param.array_size.clamp(1, 16))
                                    .map(move |at| (param.resource_index as u32 + at).to_string())
                            })
                            .collect();
                        let control: Vec<String> = program
                            .texture_control
                            .iter()
                            .map(|(base, unit)| format!("sa{base}->u{unit}"))
                            .collect();
                        format!(
                            "declared [{}] tex-control [{}]",
                            units.join(","),
                            control.join(",")
                        )
                    },
                )
            };
            lines.push(format!(
                "scene {scene_index} draw {draw_index}: pair {:016x} fprog {:#x} frag-enabled {} \
                 blend {:?} depth func {} write {} bias {:?} cull {}/{} space {} two-sided {} \
                 stencil-front {:?} stencil-back {:?} indices {} prim {} viewport {:?} enable {:#x} clip {:#x}{:?} \
                 frag-sa {} vert-sa {} frag-bind [{}] vert-bind [{}] frag {} vert {}",
                pair_id(&gxp.vprog, &gxp.fprog),
                gxp.fprog_header,
                gxp.fragment_program_enabled,
                gxp.blend_state,
                gxp.depth_func,
                gxp.depth_write,
                gxp.depth_bias,
                gxp.cull_mode,
                effective_cull_mode(&draw.space, gxp.cull_mode),
                match draw.space {
                    DrawSpace::Mvp(_) => "mvp",
                    DrawSpace::Ndc => "ndc",
                    DrawSpace::Pixel => "pixel",
                },
                gxp.two_sided,
                &gxp.stencil[..7],
                &gxp.stencil[7..],
                gxp.index_count,
                gxp.primitive,
                draw.viewport,
                draw.viewport_enable,
                draw.region_clip.mode,
                draw.region_clip.rect,
                sa_lanes(&gxp.frag_sa),
                sa_lanes(&gxp.vert_sa),
                bindings(&gxp.textures),
                bindings(&gxp.vertex_textures),
                declared(&gxp.fprog),
                declared(&gxp.vprog),
            ));
        }
        if scene.draws.len() > MAX_LOGGED_DRAWS {
            lines.push(format!(
                "scene {scene_index}: {} more draws not logged",
                scene.draws.len() - MAX_LOGGED_DRAWS
            ));
        }
    }
    lines
}

/// Log one sampled chain's per-scene surface statistics beside its
/// draw lines, then hand the targets back exactly as an unsampled
/// chain would have left them: readback bytes the diagnostic alone
/// forced are cleared, so writeback selection and the final-image
/// One scene's substitution verdict line for the
/// surface diagnostic: each binding direct, converted,
/// CPU-reconstructed, or left to the guest bytes /
/// depth conversion at plan time.
pub(super) fn substitution_verdict_line(
    scene: &RenderScene,
    index: usize,
    direct: &DirectBinds,
) -> String {
    let mut verdicts: Vec<String> = Vec::new();
    for (draw_index, draw) in scene.draws.iter().take(6).enumerate() {
        let Some(gxp) = draw.gxp.as_ref() else {
            continue;
        };
        for (vertex, bound_textures) in
            [(false, &gxp.textures), (true, &gxp.vertex_textures)]
        {
            for bound in bound_textures.iter().take(8) {
                let action = direct
                    .iter()
                    .find(|(at, stage, unit, _)| {
                        *at == draw_index
                            && *stage == vertex
                            && *unit == bound.unit as u32
                    })
                    .map_or("leave", |(_, _, _, bind)| match bind {
                        SampleBind::Direct(_) => "direct",
                        SampleBind::Convert(ConvertBind::Shader { .. }) => {
                            "convert-shader"
                        }
                        SampleBind::Convert(ConvertBind::Byte {
                            decode: Some(_),
                            ..
                        }) => "convert-decode",
                        SampleBind::Convert(ConvertBind::Byte { .. }) => "convert-byte",
                        SampleBind::Earlier => "cpu-or-self",
                    });
                verdicts.push(format!(
                    "d{draw_index}{}u{}:{action}",
                    if vertex { "v" } else { "f" },
                    bound.unit
                ));
            }
        }
    }
    format!(
        "scene {index} substitution [{}]",
        verdicts.join(" ")
    )
}

/// present see no difference.
pub(super) fn log_chain_surface_stats(targets: &mut [GxmChainTarget], diag: &ChainSurfaceDiag) {
    for line in &diag.draw_lines {
        tracing::info!(target: "vitars::gxm", "gxm vulkan: surface diag chain {} {line}", diag.chain);
    }
    for line in &diag.verdict_lines {
        tracing::info!(target: "vitars::gxm", "gxm vulkan: surface diag chain {} {line}", diag.chain);
    }
    tracing::info!(
        target: "vitars::gxm",
        "gxm vulkan: surface diag chain {} dummy-binds chain {} total {}",
        diag.chain,
        dummy_binds_total().saturating_sub(diag.dummy_start),
        dummy_binds_total()
    );
    let total = targets.len();
    for (index, target) in targets.iter_mut().enumerate() {
        if index < MAX_LOGGED_SCENES {
            let kind = ColourKind::of(&RttTarget {
                data_addr: target.data_addr,
                width: target.width,
                height: target.height,
                format: target.format,
                gamma: target.gamma,
                msaa_downscale: false,
                multisample: 0,
                stride_px: target.stride_px,
            });
            let stats = surface_stats(&target.rgba, kind, target.width, target.height);
            tracing::info!(
                target: "vitars::gxm",
                "gxm vulkan: surface diag chain {} scene {index}{} target {:#x} {}x{} stride {} format {:#x} gamma {} kind {kind:?} raw-msaa {} texels {} sampled {} nonzero-rgb {} nonzero-alpha {} min [{:.4} {:.4} {:.4} {:.4}] max [{:.4} {:.4} {:.4} {:.4}] mean [{:.4} {:.4} {:.4} {:.4}] non-finite {}",
                diag.chain,
                if index + 1 == total { " (final)" } else { "" },
                target.data_addr,
                target.width,
                target.height,
                target.stride_px,
                target.format,
                target.gamma,
                target.raw_msaa,
                stats.texels,
                stats.sampled,
                stats.nonzero_rgb,
                stats.nonzero_alpha,
                stats.min[0], stats.min[1], stats.min[2], stats.min[3],
                stats.max[0], stats.max[1], stats.max[2], stats.max[3],
                stats.mean[0], stats.mean[1], stats.mean[2], stats.mean[3],
                stats.non_finite,
            );
        }
        if !diag.readbacks.get(index).copied().unwrap_or(false) {
            target.rgba = Arc::from(&[][..]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_black_surface_and_a_lit_one_are_told_apart() {
        let black = [0u8, 0, 0, 255].repeat(4);
        let stats = surface_stats(&black, ColourKind::Unorm8, 2, 2);
        assert_eq!(stats.sampled, 4);
        assert_eq!(stats.nonzero_rgb, 0, "opaque black is black");
        assert_eq!(stats.nonzero_alpha, 4);
        assert_eq!(stats.max[3], 1.0);

        let lit = [255u8, 0, 0, 255, 0, 128, 0, 255, 0, 0, 0, 0, 10, 20, 30, 40];
        let stats = surface_stats(&lit, ColourKind::Unorm8, 2, 2);
        assert_eq!(stats.nonzero_rgb, 3);
        assert_eq!(stats.nonzero_alpha, 3);
        assert_eq!(stats.max[0], 1.0);
        assert!((stats.mean[1] - (128.0 / 255.0 + 20.0 / 255.0) / 4.0).abs() < 1e-9);
    }

    #[test]
    fn float_and_raw_surfaces_report_their_own_values() {
        // One texel: (1.0, -0.5, NaN, 0.0) as halves.
        let halves = [0x3c00u16, 0xb800, 0x7e00, 0x0000];
        let bytes: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
        let stats = surface_stats(&bytes, ColourKind::Float16, 1, 1);
        assert_eq!(stats.nonzero_rgb, 1, "NaN is not zero, and is named separately");
        assert_eq!(stats.non_finite, 1);
        assert_eq!(stats.min[1], -0.5);
        assert_eq!(stats.max[0], 1.0);

        let raw = [0u8; 8];
        let stats = surface_stats(&raw, ColourKind::Raw64, 1, 1);
        assert_eq!(stats.nonzero_rgb, 0);
        let raw = [1u8, 0, 0, 0, 0, 0, 0, 0];
        let stats = surface_stats(&raw, ColourKind::Raw64, 1, 1);
        assert_eq!(stats.nonzero_rgb, 1);
    }

    #[test]
    fn the_scan_is_bounded_and_empty_bytes_sample_nothing() {
        let bytes = vec![7u8; 4 * 200_000];
        let stats = surface_stats(&bytes, ColourKind::Unorm8, 1000, 200);
        assert_eq!(stats.texels, 200_000);
        assert!(stats.sampled <= MAX_SAMPLED_TEXELS, "sampled {}", stats.sampled);
        assert_eq!(stats.nonzero_rgb, stats.sampled);

        let stats = surface_stats(&[], ColourKind::Unorm8, 960, 544);
        assert_eq!(stats.sampled, 0);
        assert_eq!(stats.nonzero_rgb, 0);
        assert_eq!(stats.min, [0.0; 4]);
    }
}
