//! The surface diagnostic's draw-state and substitution
//! verdict lines: what a sampled chain's non-final scenes
//! drew and how each binding was answered, captured beside
//! the surface statistics they explain.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::scene_draw_shape::effective_cull_mode;
use super::scene_plan_surface::ConvertBind;
use super::scene_plan_surface::DirectBinds;
use super::scene_plan_surface::SampleBind;
use super::scene_surface_stats::MAX_LOGGED_SCENES;
use vitars_platform::gpu::DrawSpace;
use vitars_platform::gpu::GxpTex;
use vitars_platform::gpu::RenderScene;

/// Draw-state lines logged per non-final scene.
const MAX_LOGGED_DRAWS: usize = 6;
/// Texture bindings named per draw line.
const MAX_LOGGED_BINDINGS: usize = 8;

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
pub(crate) fn chain_draw_lines(scenes: &[RenderScene]) -> Vec<String> {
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

/// One scene's substitution verdict line for the
/// surface diagnostic: each binding direct, converted,
/// CPU-reconstructed, or left to the guest bytes /
/// depth conversion at plan time.
pub(crate) fn substitution_verdict_line(
    scene: &RenderScene,
    index: usize,
    direct: &DirectBinds,
) -> String {
    let mut verdicts: Vec<String> = Vec::new();
    for (draw_index, draw) in scene.draws.iter().take(6).enumerate() {
        let Some(gxp) = draw.gxp.as_ref() else {
            continue;
        };
        for (vertex, bound_textures) in [(false, &gxp.textures), (true, &gxp.vertex_textures)] {
            for bound in bound_textures.iter().take(8) {
                let action = direct
                    .iter()
                    .find(|held| {
                        held.draw == draw_index
                            && held.vertex == vertex
                            && held.unit == bound.unit as u32
                    })
                    .map_or("leave", |held| match &held.bind {
                        SampleBind::Direct(_) => "direct",
                        SampleBind::Convert(ConvertBind::Shader { .. }) => "convert-shader",
                        SampleBind::Convert(ConvertBind::Byte {
                            decode: Some(_), ..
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
    format!("scene {index} substitution [{}]", verdicts.join(" "))
}
