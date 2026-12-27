//! The per-pass clip verdict: the pair identity and
//! published pair key it memoises by, and the verdict
//! state measured over a pass's perspective draws.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::scene_plan_scene::PlannedScene;
use crate::gxm::ClipStats;
use crate::gxm::DEPTH_FIT_RECIP_W;
use crate::gxm::NegW;
use crate::gxm::draw_dual_source;
use crate::gxm::measure_clip;
use std::collections::HashMap;
use std::sync::Arc;
use vitars_platform::gpu::GxpRecompile;
use vitars_platform::gpu::RenderScene;
use vitars_platform::gpu::SCE_GXM_VIEWPORT_DISABLED;

/// Identity of one shader pair plus the fixed-function state the
/// published pair key folds in, for memoising that key. The entry keeps
/// both blob `Arc`s, which is what makes the pointers safe to identify
/// them by.
#[derive(PartialEq, Eq, Hash)]
pub(crate) struct PairIdentity {
    pub(crate) vptr: usize,
    pub(crate) vlen: usize,
    pub(crate) fptr: usize,
    pub(crate) flen: usize,
    pub(crate) pptr: usize,
    pub(crate) plen: usize,
    pub(crate) blend: [u8; 7],
    pub(crate) depth_write: bool,
    pub(crate) depth_func: u32,
    pub(crate) depth_bias: (i32, i32),
    pub(crate) fragment_program_enabled: bool,
    pub(crate) dual_source: bool,
}

/// The published pair key: FNV-1a over both containers, the patched
/// container, the blend equation and the depth state. The same value
/// the wgpu path names pairs by in every diagnostic.
pub(crate) fn pair_key_value(gxp: &GxpRecompile, dual_source: bool) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let depth = [
        gxp.depth_write as u8,
        (gxp.depth_func >> 22) as u8 & 0x7,
        gxp.fragment_program_enabled as u8,
        dual_source as u8,
    ];
    for b in gxp
        .vprog
        .iter()
        .chain(gxp.fprog.iter())
        .chain(gxp.fprog_patched_vprog.iter())
        .chain(gxp.blend_state.iter())
        .chain(depth.iter())
    {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The per-pass clip-`w` sign verdict and depth fit, measured the same
/// way the wgpu path measures them: interpreting each pair's vertex
/// program over its own mesh, voting over the pass's perspective draws,
/// settling per target address and extent once evidence exists. The
/// measurement itself is shared (`measure_clip`); only the verdict
/// state lives here, beside the pipelines it feeds.
pub(crate) struct ClipVerdict {
    pub(crate) mode: NegW,
    pub(crate) by_key: HashMap<u64, Option<ClipStats>>,
    pub(crate) retry: HashMap<u64, u32>,
    pub(crate) by_target: HashMap<(u32, u32, u32), (bool, (f32, f32))>,
    pub(crate) pair_keys: HashMap<PairIdentity, (u64, Arc<[u8]>, Arc<[u8]>, Arc<[u8]>)>,
}

impl ClipVerdict {
    pub(crate) fn new() -> Self {
        Self {
            mode: match vitars_platform::knobs::var("VITARS_GXP_NEGW")
                .ok()
                .as_deref()
            {
                Some("0") | Some("off") => NegW::Off,
                Some("negate") => NegW::Negate,
                Some("force") => NegW::Force,
                _ => NegW::Auto,
            },
            by_key: HashMap::new(),
            retry: HashMap::new(),
            by_target: HashMap::new(),
            pair_keys: HashMap::new(),
        }
    }

    pub(crate) fn pair_key(&mut self, gxp: &GxpRecompile, dual_source: bool) -> u64 {
        let id = PairIdentity {
            vptr: gxp.vprog.as_ptr() as usize,
            vlen: gxp.vprog.len(),
            fptr: gxp.fprog.as_ptr() as usize,
            flen: gxp.fprog.len(),
            pptr: gxp.fprog_patched_vprog.as_ptr() as usize,
            plen: gxp.fprog_patched_vprog.len(),
            blend: gxp.blend_state,
            depth_write: gxp.depth_write,
            depth_func: gxp.depth_func,
            depth_bias: gxp.depth_bias,
            fragment_program_enabled: gxp.fragment_program_enabled,
            dual_source,
        };
        if let Some((key, _, _, _)) = self.pair_keys.get(&id) {
            return *key;
        }
        if self.pair_keys.len() >= 4096 {
            self.pair_keys.clear();
        }
        let key = pair_key_value(gxp, dual_source);
        self.pair_keys.insert(
            id,
            (
                key,
                gxp.vprog.clone(),
                gxp.fprog.clone(),
                gxp.fprog_patched_vprog.clone(),
            ),
        );
        key
    }

    /// Whether one pair takes the pass correction: a measured pair
    /// with a projection, or one entirely behind the eye, does; an
    /// unmeasured pair follows the pass.
    pub(crate) fn pair_takes(&self, key: u64) -> bool {
        match self.by_key.get(&key) {
            Some(Some(stats)) => stats.depth_fit.is_some() || stats.in_front == 0,
            _ => true,
        }
    }

    /// Decide this pass's verdict and depth fit.
    pub(crate) fn decide(&mut self, scene: &RenderScene) -> (bool, (f32, f32)) {
        match self.mode {
            NegW::Off => return (false, DEPTH_FIT_RECIP_W),
            NegW::Force => return (true, DEPTH_FIT_RECIP_W),
            NegW::Auto | NegW::Negate => {}
        }
        let target = scene
            .target
            .as_ref()
            .map(|t| (t.data_addr, t.width, t.height))
            .unwrap_or((0, 0, 0));
        if let Some(&decided) = self.by_target.get(&target) {
            return decided;
        }
        let (mut in_front, mut behind) = (0usize, 0usize);
        let (mut in_front_p, mut behind_p) = (0usize, 0usize);
        let (mut fit, mut best_spread) = (None, 0.0f32);
        for draw in &scene.draws {
            let Some(gxp) = draw.gxp.as_ref() else {
                continue;
            };
            if gxp.viewport_enable == SCE_GXM_VIEWPORT_DISABLED {
                continue;
            }
            let key = self.pair_key(gxp, draw_dual_source(gxp));
            let stats = match self.by_key.get(&key) {
                Some(stats) => stats.clone(),
                None => {
                    if self.retry.len() >= 4096 {
                        self.retry.clear();
                    }
                    let seen = self.retry.entry(key).or_insert(0);
                    *seen = seen.saturating_add(1);
                    if !seen.is_power_of_two() && !crate::gpu_state::gxp_clip_retry_every_frame() {
                        continue;
                    }
                    let stats = measure_clip(gxp, key);
                    let empty = stats
                        .as_ref()
                        .is_some_and(|s| s.in_front == 0 && s.behind == 0);
                    if !empty {
                        if self.by_key.len() >= 4096 {
                            self.by_key.clear();
                        }
                        self.by_key.insert(key, stats.clone());
                    }
                    stats
                }
            };
            let Some(stats) = stats else { continue };
            in_front += stats.in_front;
            behind += stats.behind;
            if let Some(f) = stats.depth_fit {
                in_front_p += stats.in_front;
                behind_p += stats.behind;
                if stats.w_spread > best_spread {
                    best_spread = stats.w_spread;
                    fit = Some(f);
                }
            }
        }
        let whole_pass = behind > 0 && in_front == 0;
        let perspective = behind_p > 0 && in_front_p == 0;
        let correct = if in_front_p + behind_p > 0 {
            perspective
        } else {
            whole_pass
        };
        let decided = (correct, fit.unwrap_or(DEPTH_FIT_RECIP_W));
        if in_front + behind > 0 {
            if self.by_target.len() >= 1024 {
                self.by_target.clear();
            }
            self.by_target.insert(target, decided);
        }
        decided
    }

    /// Patch the measured verdict into every planned
    /// draw's depth block: the sign word at word 2
    /// and the depth fit at words 4 and 5, the
    /// spelling planning laid out uncorrected. A
    /// draw takes the correction only where the
    /// scene verdict, its pair and its viewport all
    /// take it; the fit patches into every draw
    /// either way. An empty plan measures nothing:
    /// a scene with no planned draw neither measures
    /// nor settles a verdict. Draws sharing one
    /// depth block share its pair and viewport by
    /// the block's key, so the repeated patch spells
    /// the same words.
    pub(crate) fn patch_planned(&mut self, scene: &RenderScene, planned: &mut PlannedScene) {
        if planned.draws.is_empty() {
            return;
        }
        let (scene_negw, depth_fit) = self.decide(scene);
        for draw in &planned.draws {
            let corrected = scene_negw && self.pair_takes(draw.pair_key) && draw.viewport_enabled;
            let sign = clip_sign(corrected, self.mode);
            let base = draw.depth_block_offset as usize;
            planned.arena[base + 8..base + 12].copy_from_slice(&sign.to_le_bytes());
            planned.arena[base + 16..base + 20].copy_from_slice(&depth_fit.0.to_le_bytes());
            planned.arena[base + 20..base + 24].copy_from_slice(&depth_fit.1.to_le_bytes());
        }
    }
}

/// The sign word one draw's depth block patches in
/// once the pass verdict is measured: uncorrected
/// draws keep the spelling planning laid out,
/// whatever mode measured them; a corrected draw
/// under `Negate` negates the whole clip vector,
/// and a corrected draw under every other mode
/// flips `w` alone, the measured spelling. A wrong
/// arm here is a wrong picture whole - a pass
/// clipped away black, or turned 180 degrees with
/// every glyph mirrored - so each mode is pinned
/// corrected and uncorrected alike, including the
/// corrected `Off` arm the verdict itself never
/// decides, exactly as the planner spelled it.
pub(crate) fn clip_sign(corrected: bool, mode: NegW) -> f32 {
    match (corrected, mode) {
        (false, _) => 1.0,
        (true, NegW::Negate) => -1.0,
        (true, _) => 2.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::draw::StencilRefs;
    use crate::vulkan::scene_plan::{ColourStart, PlannedDraw};
    use crate::vulkan::scene_plan_scene::SceneAssembly;
    use crate::vulkan::scene_plan_spares::PlanSpares;
    use crate::vulkan::translate::ColourKind;
    use ash::vk;
    use vitars_platform::gpu::RttTarget;
    #[test]
    fn clip_sign_names_each_mode_corrected_and_not() {
        // Uncorrected is the laid-out spelling under
        // every mode: no mode corrects a draw the
        // verdict, pair and viewport did not take.
        for mode in [NegW::Off, NegW::Auto, NegW::Negate, NegW::Force] {
            assert_eq!(clip_sign(false, mode), 1.0);
        }
        // Corrected, only `Negate` negates the whole
        // vector; the measured flip-`w` spelling
        // serves `Auto` and `Force`, and the table's
        // `Off` arm as spelled.
        assert_eq!(clip_sign(true, NegW::Negate), -1.0);
        assert_eq!(clip_sign(true, NegW::Auto), 2.0);
        assert_eq!(clip_sign(true, NegW::Force), 2.0);
        assert_eq!(clip_sign(true, NegW::Off), 2.0);
    }

    fn verdict(mode: NegW) -> ClipVerdict {
        ClipVerdict {
            mode,
            by_key: HashMap::new(),
            retry: HashMap::new(),
            by_target: HashMap::new(),
            pair_keys: HashMap::new(),
        }
    }

    fn planned_draw(pair_key: u64, viewport_enabled: bool, offset: u64) -> PlannedDraw {
        PlannedDraw {
            pipeline: 0,
            vertex_buffer: None,
            vertex_offset: 0,
            packed_stride: 0,
            index_buffer: None,
            index_offset: 0,
            index_count: 0,
            index_type: vk::IndexType::UINT16,
            uniforms: Vec::new(),
            textures: Vec::new(),
            viewport: vk::Viewport::default(),
            scissor: vk::Rect2D::default(),
            stencil_refs: StencilRefs { front: 0, back: 0 },
            depth_block_offset: offset,
            pair_key,
            viewport_enabled,
            needs_dest: false,
            self_refills: Vec::new(),
        }
    }

    fn planned_scene(draws: Vec<PlannedDraw>) -> PlannedScene {
        let mut spares = PlanSpares::default();
        let mut planned = PlannedScene::assemble(
            SceneAssembly {
                depth_only: false,
                depth_unused: false,
                guest_width: 8,
                guest_height: 4,
                scale: 1,
                colour: ColourKind::Unorm8,
                guest_format: 0,
                depth_format: vk::Format::D24_UNORM_S8_UINT,
                samples: 1,
                stored_width: 8,
                stored_height: 4,
                raw_msaa: false,
                expand: None,
                dest_input: false,
                start: ColourStart::Clear([0.0; 4]),
                adopt_colour: false,
                adopt_depth: false,
                readback: false,
                retain_colour: false,
                depth_load: None,
                depth_store: None,
                depth_sample_store: None,
                stencil_addr: 0,
                depth_store_sampleable: false,
                colour_addr: 0x1000,
                colour_bytes: 8 * 4 * 4,
                has_draws: true,
                depth_clear: 1.0,
                stencil_clear: 0,
                arena_reserve: 0,
                draw_count: draws.len(),
            },
            &mut spares,
        );
        planned.arena = vec![0xaa; 336];
        planned.draws = draws;
        planned
    }

    fn scene() -> RenderScene {
        RenderScene {
            target: Some(RttTarget {
                data_addr: 0x1000,
                width: 8,
                height: 4,
                format: 0,
                gamma: false,
                msaa_downscale: false,
                multisample: 0,
                stride_px: 8,
            }),
            ..RenderScene::default()
        }
    }

    fn word(arena: &[u8], offset: usize) -> f32 {
        f32::from_le_bytes(arena[offset..offset + 4].try_into().expect("word"))
    }

    #[test]
    fn patch_planned_patches_sign_and_fit_by_arm() {
        // Force corrects the scene whole: the taken
        // draw flips w, the viewport-disabled draw
        // and the pair measured in front keep the
        // laid-out sign, and the reciprocal fit
        // patches into every block either way.
        let mut clip = verdict(NegW::Force);
        clip.by_key.insert(
            7,
            Some(ClipStats {
                in_front: 3,
                ..ClipStats::default()
            }),
        );
        let mut planned = planned_scene(vec![
            planned_draw(1, true, 0),
            planned_draw(2, false, 112),
            planned_draw(7, true, 224),
        ]);
        clip.patch_planned(&scene(), &mut planned);
        assert_eq!(word(&planned.arena, 8), 2.0);
        assert_eq!(word(&planned.arena, 112 + 8), 1.0);
        assert_eq!(word(&planned.arena, 224 + 8), 1.0);
        for base in [0, 112, 224] {
            assert_eq!(word(&planned.arena, base + 16), DEPTH_FIT_RECIP_W.0);
            assert_eq!(word(&planned.arena, base + 20), DEPTH_FIT_RECIP_W.1);
            // Nothing beside the three patched words
            // moves: the block's other words are the
            // draw state's own spelling.
            for at in (base..base + 112).filter(|at| {
                !(base + 8..base + 12).contains(at) && !(base + 16..base + 24).contains(at)
            }) {
                assert_eq!(planned.arena[at], 0xaa, "byte {at}");
            }
        }
        // Off corrects nothing, whatever the draw.
        let mut clip = verdict(NegW::Off);
        let mut planned = planned_scene(vec![planned_draw(1, true, 0)]);
        clip.patch_planned(&scene(), &mut planned);
        assert_eq!(word(&planned.arena, 8), 1.0);
        assert_eq!(word(&planned.arena, 20), DEPTH_FIT_RECIP_W.1);
    }

    #[test]
    fn patch_planned_spells_the_settled_negate_verdict() {
        // A settled Negate verdict negates the whole
        // vector and patches its measured fit, not
        // the reciprocal spelling. Two draws sharing
        // one block patch it to the same words.
        let mut clip = verdict(NegW::Negate);
        clip.by_target.insert((0x1000, 8, 4), (true, (0.25, -0.5)));
        let mut planned = planned_scene(vec![planned_draw(1, true, 0), planned_draw(1, true, 0)]);
        clip.patch_planned(&scene(), &mut planned);
        assert_eq!(word(&planned.arena, 8), -1.0);
        assert_eq!(word(&planned.arena, 16), 0.25);
        assert_eq!(word(&planned.arena, 20), -0.5);
    }

    #[test]
    fn patch_planned_measures_nothing_for_an_empty_plan() {
        let mut clip = verdict(NegW::Auto);
        let mut planned = planned_scene(Vec::new());
        clip.patch_planned(&scene(), &mut planned);
        assert!(clip.by_target.is_empty() && clip.by_key.is_empty());
        assert!(planned.arena.iter().all(|byte| *byte == 0xaa));
    }
}
