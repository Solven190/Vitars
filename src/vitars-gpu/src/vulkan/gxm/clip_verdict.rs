//! The per-pass clip verdict: the pair identity and
//! published pair key it memoises by, and the verdict
//! state measured over a pass's perspective draws.

use super::*;

/// Identity of one shader pair plus the fixed-function state the
/// published pair key folds in, for memoising that key. The entry keeps
/// both blob `Arc`s, which is what makes the pointers safe to identify
/// them by.
#[derive(PartialEq, Eq, Hash)]
pub(super) struct PairIdentity {
    pub(super) vptr: usize,
    pub(super) vlen: usize,
    pub(super) fptr: usize,
    pub(super) flen: usize,
    pub(super) pptr: usize,
    pub(super) plen: usize,
    pub(super) blend: [u8; 7],
    pub(super) depth_write: bool,
    pub(super) depth_func: u32,
    pub(super) depth_bias: (i32, i32),
    pub(super) fragment_program_enabled: bool,
    pub(super) dual_source: bool,
}

/// The published pair key: FNV-1a over both containers, the patched
/// container, the blend equation and the depth state. The same value
/// the wgpu path names pairs by in every diagnostic.
pub(super) fn pair_key_value(gxp: &GxpRecompile, dual_source: bool) -> u64 {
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
pub(super) struct ClipVerdict {
    pub(super) mode: NegW,
    pub(super) by_key: HashMap<u64, Option<ClipStats>>,
    pub(super) retry: HashMap<u64, u32>,
    pub(super) by_target: HashMap<(u32, u32, u32), (bool, (f32, f32))>,
    pub(super) pair_keys: HashMap<PairIdentity, (u64, Arc<[u8]>, Arc<[u8]>, Arc<[u8]>)>,
}

impl ClipVerdict {
    pub(super) fn new() -> Self {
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

    pub(super) fn pair_key(&mut self, gxp: &GxpRecompile, dual_source: bool) -> u64 {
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
    pub(super) fn pair_takes(&self, key: u64) -> bool {
        match self.by_key.get(&key) {
            Some(Some(stats)) => stats.depth_fit.is_some() || stats.in_front == 0,
            _ => true,
        }
    }

    /// Decide this pass's verdict and depth fit.
    pub(super) fn decide(&mut self, scene: &RenderScene) -> (bool, (f32, f32)) {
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
pub(super) fn clip_sign(corrected: bool, mode: NegW) -> f32 {
    match (corrected, mode) {
        (false, _) => 1.0,
        (true, NegW::Negate) => -1.0,
        (true, _) => 2.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
