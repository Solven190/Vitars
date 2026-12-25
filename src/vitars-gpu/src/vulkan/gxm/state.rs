//! Scene state the direct Vulkan GXM renderer plans against:
//! pipeline and sampler cache keys, planned draws and textures,
//! retained colour and depth-stencil surfaces, and the pure
//! helpers that judge guest state before any Vulkan object for
//! a scene exists. The renderer itself lives in the parent
//! module; everything here is visible to it alone.

use super::*;

/// Diagnostic knobs that would change the picture the wgpu path draws
/// for this scene. The direct path is measured against that picture,
/// so while one is set the scene stays there instead of silently
/// ignoring the knob.
pub(super) fn diagnostic_knob_set() -> bool {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SET.get_or_init(diagnostic_knob_set_uncached)
}

fn diagnostic_knob_set_uncached() -> bool {
    let flag = vitars_platform::knobs::flag;
    let var = vitars_platform::knobs::var;
    var("VITARS_GXP_LIVE").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_ONLY").is_ok_and(|v| !v.trim().is_empty())
        || flag("VITARS_GXP_SOLID")
        || flag("VITARS_GXP_NODEPTH")
        || flag("VITARS_GXP_NOBLEND")
        || flag("VITARS_GXP_FORCE")
        || flag("VITARS_GXP_ALLOW_FIXED_FUNCTION")
        || flag("VITARS_GXP_STRICT")
        || var("VITARS_GXP_KEYCOLOR").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_KEYS").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_EXCLUDE").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_RETURN").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_RETURN_KEYS").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_WGSL_OVERRIDE_DIR").is_ok()
        || var("VITARS_GXP_WGSL_OVERRIDE_TEXT").is_ok()
        || var("VITARS_GXP_ZFIX").is_ok_and(|v| !matches!(v.trim(), "" | "viewport"))
        || var("VITARS_GXP_YFLIP").is_ok_and(|v| v.trim() != "0")
        || var("VITARS_GXP_CULL").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXM_COLOR_MASK_ORDER").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_NO_STENCIL").is_ok_and(|v| v.trim() == "1")
        || var("VITARS_GXP_SA").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_FMEM").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_TEXCOORD_NUDGE").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_DEST").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_DEST_BLEND").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_DUAL_SOURCE").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_ELIDE_NOOP").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_NATIVE_F16").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_F16_RTE").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXM_RTT_CLEAR_EVERY_FRAME").is_ok_and(|v| v.trim() == "1")
        || var("VITARS_GXP_UNCLIPPED_DEPTH").is_ok_and(|v| v == "1")
        || var("VITARS_GXP_DEPTH24").is_ok_and(|v| v == "1")
}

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

pub(super) struct CachedPipeline {
    pub(super) key: PipelineKey,
    /// Cache tick of the last planning hit or creation:
    /// the eviction order at a chain begin.
    pub(super) last_used: u64,
    /// Sets 0, 1 and 3 bind buffers dynamically, so draws
    /// through this pipeline can share them per scene.
    pub(super) dynamic: bool,
    pub(super) layouts: [vk::DescriptorSetLayout; 4],
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
}

impl CachedPipeline {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every handle
        // here was created on it by `create_pipeline`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            for layout in self.layouts {
                device.destroy_descriptor_set_layout(layout, None);
            }
        }
    }
}

/// One cached composition-seed pipeline, by sample count and
/// depth format: a fullscreen texel load that writes the
/// retained colour into every sample of a multisampled pass
/// before the guest draws compose onto it. The resolve then
/// hands uncovered texels back exactly as retained, which a
/// clear or a load of undefined samples could not.
pub(super) struct CachedSeed {
    pub(super) samples: u32,
    pub(super) depth_format: vk::Format,
    /// Built against the depthless pass spelling, where
    /// `depth_format` names nothing.
    pub(super) depthless: bool,
    pub(super) colour: ColourKind,
    /// The seed forces the alpha lane to one: an
    /// F11F11F10 surface's unstored lane, exact as its
    /// CPU bytes always carried it.
    pub(super) alpha_fix: bool,
    /// The seed contracts a stored raw-sample grid into
    /// each sample instead of seeding every sample with
    /// the resolved texel.
    pub(super) raw: bool,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
}

impl CachedSeed {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every handle
        // here was created on it by `seed_pipeline`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// The cached alpha-fix pipeline: a fullscreen draw
/// writing alpha one through an alpha-only write mask
/// into a single-sample F11F11F10 attachment its seed
/// loaded, preserving the RGB halves exactly where a
/// CPU seed once forced the lane across a fence wait.
/// One entry: the attachment format is the float kind's
/// own, whatever the depth format beside it.
pub(super) struct CachedAlphaFix {
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) render_pass: vk::RenderPass,
}

impl CachedAlphaFix {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every
        // handle here was created on it by `alpha_fix_pipeline`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_render_pass(self.render_pass, None);
        }
    }
}

/// Dummy texture binds since process start: a counter
/// nothing evicts, so a sampled diagnostic chain names
/// how many silent-zero binds it paid even where the
/// once-per-unit log line fell outside the excerpt.
static DUMMY_BINDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn note_dummy_bind() -> u64 {
    DUMMY_BINDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// Say once that a final pass kept the native extent under
/// a raised internal resolution, so a run that looks
/// unscaled names why instead of reading as a dead setting.
pub(super) fn note_internal_resolution_native() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            target: "vitars::gxm",
            "gxm vulkan: internal resolution 2x asked, final pass shape keeps native extent"
        );
    });
}

pub(super) fn dummy_binds_total() -> u64 {
    DUMMY_BINDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Box-resolve a 2x RGBA8 readback to the guest extent:
/// each guest texel is the rounded mean of its four scaled
/// texels, in linear space where the attachment held sRGB
/// bytes. The scaled final pass's writeback and present
/// bytes, exactly the supersample resolve the wgpu chain
/// spells in a shader.
pub(super) fn box_downscale_2x(pixels: &[u8], width: u32, height: u32, srgb: bool) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let at = |dx: usize, dy: usize| {
                let base = ((2 * y + dy) * 2 * w + 2 * x + dx) * 4;
                [pixels[base], pixels[base + 1], pixels[base + 2], pixels[base + 3]]
            };
            let mean = average_rgba8([at(0, 0), at(1, 0), at(0, 1), at(1, 1)], srgb);
            out[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&mean);
        }
    }
    out
}

/// Nearest-upscale guest RGBA8 seed bytes to the 2x extent
/// a scaled final pass renders into: each guest texel
/// becomes its exact 2x2 block, so the composition load
/// starts from the surface the guest left, undistorted.
pub(super) fn upscale_nearest_2x(pixels: &[u8], width: u32, height: u32) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let mut out = vec![0u8; w * h * 16];
    for y in 0..h {
        for x in 0..w {
            let texel = &pixels[(y * w + x) * 4..(y * w + x) * 4 + 4];
            for dy in 0..2 {
                for dx in 0..2 {
                    let at = ((2 * y + dy) * 2 * w + 2 * x + dx) * 4;
                    out[at..at + 4].copy_from_slice(texel);
                }
            }
        }
    }
    out
}


#[cfg(test)]
mod tests {
    use super::*;

    fn byte_plan(copies: Vec<ByteCopy>, row_bytes: u32, offset: u64) -> ColourSamplePlan {
        ColourSamplePlan::Byte {
            copies,
            row_bytes,
            components: 0,
            offset,
            texel_bytes: 4,
            patch: Vec::new(),
            decode: None,
            encodes: Vec::new(),
        }
    }

    fn copy(width: u32, pitch_px: u32, rows: u32, shift: u64) -> ByteCopy {
        ByteCopy {
            source: ColourRef {
                image: vk::Image::null(),
                view: vk::ImageView::null(),
                present_view: vk::ImageView::null(),
                sample_views: [vk::ImageView::null(); 2],
                width,
                height: rows,
                kind: ColourKind::Unorm8,
                guest_format: 0,
                sampleable: false,
            },
            guest_bpp: 4,
            pitch_px,
            rows,
            shift,
            encode: None,
        }
    }

    #[test]
    fn byte_rows_covered_proves_only_written_tight_rows() {
        // Descriptor rows of 400 tight bytes at a 512 pitch
        // from offset 16; one wider-pitched surface's rows
        // cover them across row boundaries, and the padding
        // the upload never reads may stay unwritten.
        let plan = byte_plan(vec![copy(144, 144, 10, 0)], 512, 16);
        assert!(plan.byte_rows_covered(100, 10));
        // The same surface rows short leaves the last
        // descriptor rows to the zero grace.
        let plan = byte_plan(vec![copy(144, 144, 8, 0)], 512, 16);
        assert!(!plan.byte_rows_covered(100, 10));
        // A narrower surface leaves a gap in every row.
        let plan = byte_plan(vec![copy(50, 128, 10, 0)], 512, 16);
        assert!(!plan.byte_rows_covered(100, 10));
        // Two surfaces jointly cover one tight row.
        let plan = byte_plan(vec![copy(5, 5, 1, 0), copy(5, 5, 1, 20)], 40, 0);
        assert!(plan.byte_rows_covered(10, 1));
        // No copies cover nothing.
        let plan = byte_plan(Vec::new(), 40, 0);
        assert!(!plan.byte_rows_covered(10, 1));
    }

    #[test]
    fn only_always_without_write_skips_the_depth_test() {
        for func in 0..8u32 {
            assert!(depth_test_needed(func << 22, true), "func {func} writes");
            assert_eq!(
                depth_test_needed(func << 22, false),
                func != 7,
                "func {func} without write"
            );
        }
        // Padding bits outside the function field decide
        // nothing.
        assert!(!depth_test_needed((7 << 22) | 0x3f_ffff, false));
    }

    #[test]
    fn refusal_counts_name_every_reason_once() {
        let mut refusals = [0u64; IneligibleReason::ALL.len()];
        for (slot, reason) in IneligibleReason::ALL.iter().enumerate() {
            assert_eq!(reason.index(), slot, "{}", reason.as_str());
        }
        assert_eq!(refusal_counts(&refusals), "none");
        refusals[IneligibleReason::StoreWindow.index()] = 3;
        refusals[IneligibleReason::ChainShape.index()] = 1;
        assert_eq!(refusal_counts(&refusals), "store window:3 chain shape:1");
    }

    fn pipeline_key() -> PipelineKey {
        PipelineKey {
            vprog: Arc::from(&[1u8, 2, 3][..]),
            fprog: Arc::from(&[4u8, 5][..]),
            patched: Arc::from(&[][..]),
            colour_masked_off: false,
            attr_interface: 0,
            vertex_layout: vec![(0, 0, vk::Format::R32G32B32A32_SFLOAT)],
            sampler_units: vec![0],
            vertex_sampler_units: Vec::new(),
            mem_windows: [None, Some(true)],
            vsa_lanes: 2,
            fsa_lanes: 3,
            blend_state: [0; 7],
            fragment_program_enabled: true,
            depth_write: true,
            depth_func: 0,
            depth_bias: (0, 0),
            cull_mode: 0,
            stencil: [0; 14],
            two_sided: false,
            depth_format: vk::Format::D32_SFLOAT,
            colour: ColourKind::Unorm8,
            alpha_single: false,
            needs_dest: false,
            dest_input: false,
            dual_source: false,
            dest_blend: None,
            primitive: 0,
            samples: 1,
            depth_clamp: false,
            depth_only: false,
            depthless: false,
        }
    }

    /// The sampler downgrade table: linear asks on a format the
    /// device cannot filter linearly fall to nearest whole with
    /// anisotropy 1; all-linear on a supported format takes the
    /// cap; any nearest leg or a zero mip filter keeps
    /// anisotropy at 1 while the linear legs stay linear.
    /// The scaled final pass's resolve and seed, exact:
    /// box means round, nearest blocks replicate.
    #[test]
    fn scaled_resolve_and_seed_are_exact() {
        // One guest texel from four scaled: (0 + 64 + 128
        // + 255) / 4 rounds to 112.
        let scaled: Vec<u8> = [0u8, 64, 128, 255]
            .iter()
            .flat_map(|&r| [r, 255, 0, 255])
            .collect();
        assert_eq!(box_downscale_2x(&scaled, 1, 1, false), vec![112, 255, 0, 255]);
        // A solid guest texel upscales to its exact block
        // and resolves back to itself, either spelling.
        let guest = vec![10u8, 20, 30, 40, 200, 210, 220, 230];
        let up = upscale_nearest_2x(&guest, 2, 1);
        assert_eq!(up.len(), guest.len() * 4);
        assert_eq!(box_downscale_2x(&up, 2, 1, false), guest);
        assert_eq!(box_downscale_2x(&up, 2, 1, true), guest);
        // sRGB bytes average in linear space: one, two and
        // three white texels of four resolve to 137, 188
        // and 225, not the byte means 64, 128 and 191.
        // Alpha averages plain under either spelling.
        for (white, want) in [(1usize, 137u8), (2, 188), (3, 225)] {
            let scaled: Vec<u8> = (0..4)
                .flat_map(|i| {
                    let v = if i < white { 255 } else { 0 };
                    [v, v, v, [0u8, 64, 128, 255][i]]
                })
                .collect();
            assert_eq!(
                box_downscale_2x(&scaled, 1, 1, true),
                vec![want, want, want, 112],
                "{white} white of four"
            );
        }
    }

    #[test]
    fn sampler_key_downgrades_only_what_the_device_cannot_filter() {
        // (min, mag, mip, supported, cap) -> (min, mag, mip, aniso)
        let cases: [((bool, bool, u32, bool, u32), (bool, bool, bool, u32)); 8] = [
            // All-linear ask, unsupported format: nearest whole.
            ((true, true, 1, false, 16), (false, false, false, 1)),
            // All-linear ask, supported: linear whole, cap taken.
            ((true, true, 1, true, 16), (true, true, true, 16)),
            ((true, true, 2, true, 4), (true, true, true, 4)),
            // Nearest minification keeps anisotropy at 1:
            // the guest may be sampling data exactly.
            ((false, true, 1, true, 16), (false, true, true, 1)),
            // Nearest magnification does not withhold it:
            // anisotropy is a minification footprint, and
            // min-linear with mag-nearest is the common
            // guest pairing.
            ((true, false, 1, true, 16), (true, false, true, 16)),
            // Mip filter zero: no mip linear, no anisotropy.
            ((true, true, 0, true, 16), (true, true, false, 1)),
            // Nearest ask stays nearest even where linear works.
            ((false, false, 0, true, 16), (false, false, false, 1)),
            // Cap 1 (the device behaviour) stays 1 all-linear.
            ((true, true, 1, true, 1), (true, true, true, 1)),
        ];
        for ((min, mag, mip, supported, cap), want) in cases {
            let key = sampler_key(min, mag, mip, supported, cap, 2, 3, 1, 4);
            assert_eq!(
                (key.min_linear, key.mag_linear, key.mip_linear, key.anisotropy),
                want,
                "min {min} mag {mag} mip {mip} supported {supported} cap {cap}"
            );
            // Addressing and LOD pass through untouched.
            assert_eq!((key.addr_u, key.addr_v, key.lod_min), (2, 3, 1));
            assert_eq!(key.max_lod_bits, 3.0f32.to_bits());
        }
        // A single-level chain clamps max LOD to zero.
        let key = sampler_key(true, true, 1, true, 8, 0, 0, 0, 1);
        assert_eq!(key.max_lod_bits, 0.0f32.to_bits());
        assert_eq!(key.anisotropy, 8);
    }

    #[test]
    fn absorb_key_recycles_the_key_lists_cleared() {
        // A pipeline-cache hit must hand the key's lists
        // back as spares in their own allocations, cleared,
        // so the next draw refills instead of allocating.
        let key = pipeline_key();
        let layout_ptr = key.vertex_layout.as_ptr();
        let sampler_ptr = key.sampler_units.as_ptr();
        let mut spares = PlanSpares::default();
        spares.absorb_key(key);
        assert!(spares.vertex_layout.is_empty());
        assert_eq!(spares.vertex_layout.as_ptr(), layout_ptr);
        assert!(spares.sampler_units.is_empty());
        assert_eq!(spares.sampler_units.as_ptr(), sampler_ptr);
        assert!(spares.vertex_sampler_units.is_empty());
    }

    #[test]
    fn absorb_scene_recycles_the_scene_buffers_cleared() {
        // A submitted scene must hand its arena, staging,
        // draw, texture and geometry buffers back as
        // spares in their own allocations, cleared, so
        // the next scene refills instead of allocating.
        let mut planned = PlannedScene {
            depth_only: false,
            depth_unused: false,
            width: 1,
            height: 1,
            scale: 1,
            colour: ColourKind::Unorm8,
            guest_format: 0,
            depth_format: vk::Format::D24_UNORM_S8_UINT,
            samples: 1,
            stored_width: 1,
            stored_height: 1,
            raw_msaa: false,
            expand: None,
            self_start: Vec::new(),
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
            colour_addr: 0,
            colour_range: 0,
            writes_colour: false,
            depth_clear: 1.0,
            stencil_clear: 0,
            draws: Vec::with_capacity(4),
            textures: Vec::with_capacity(2),
            arena: Vec::with_capacity(64),
            geometry: HashMap::new(),
            dynamic_packed: HashMap::new(),
            sa_banks: HashMap::new(),
            sa_dedup_hits: 0,
            sa_dedup_bytes: 0,
            window_blocks: HashMap::new(),
            window_buckets: Vec::new(),
            window_dedup_hits: 0,
            window_dedup_bytes: 0,
            window_fills: Vec::new(),
            depth_blocks: HashMap::new(),
            depth_dedup_hits: 0,
            depth_dedup_bytes: 0,
            arena_bytes: ArenaBytes::default(),
            dynamic_clamped: HashMap::new(),
            staging: Vec::with_capacity(32),
            staging_len: 0,
            staging_writes: Vec::with_capacity(2),
        };
        // Family placements count exact, padding apart:
        // geometry 12 at 0, SA 16 aligned to 16 (pad 4),
        // a zero tail of 8, window 20 at 40, depth 112
        // aligned to 64 (pad 4).
        assert_eq!(
            planned
                .arena_reserve(ArenaFamily::Geometry, 12, 4)
                .expect("geometry"),
            0
        );
        assert_eq!(
            planned.arena_reserve(ArenaFamily::Sa, 16, 16).expect("sa"),
            16
        );
        planned.arena_append_zero(ArenaFamily::Geometry, 8);
        assert_eq!(
            planned
                .arena_reserve(ArenaFamily::Window, 20, 4)
                .expect("window"),
            40
        );
        assert_eq!(
            planned
                .arena_reserve(ArenaFamily::Depth, 112, 64)
                .expect("depth"),
            64
        );
        assert_eq!(
            planned.arena_bytes,
            ArenaBytes {
                geometry: 20,
                sa: 16,
                window: 20,
                depth: 112,
                pad: 8,
            }
        );
        assert_eq!(planned.arena_bytes.total(), planned.arena.len() as u64);
        assert_eq!(planned.arena.len(), 176);
        // Staging pieces interleave direct and filled:
        // the plain copy records its source and copies
        // nothing into the filled list, the produced
        // pieces land there packed, and every piece
        // keeps the logical offset the old whole-list
        // staging gave it, alignment padding included.
        let decode = Texels::ready(vec![9; 8]);
        assert_eq!(
            planned.staging_direct(decode, 2..6, 4).expect("direct"),
            0
        );
        assert!(planned.staging.is_empty(), "direct copied in planning");
        assert_eq!(planned.staging_push(&[4, 5], 4).expect("filled"), 4);
        assert_eq!(
            planned.staging_built(4, |staging| staging.extend_from_slice(&[7, 7, 7])),
            8
        );
        assert_eq!(planned.staging_len, 11);
        assert_eq!(planned.staging, [4, 5, 7, 7, 7], "filled bytes only");
        // The submit write, replayed into a buffer,
        // lands every piece exact at its offset.
        let mut mapped = vec![0u8; planned.staging_len];
        for write in &planned.staging_writes {
            match &write.source {
                StagingSource::Filled(range) => {
                    mapped[write.dst..write.dst + range.len()]
                        .copy_from_slice(&planned.staging[range.clone()]);
                }
                StagingSource::Direct(source, range) => {
                    mapped[write.dst..write.dst + range.len()]
                        .copy_from_slice(&source[range.clone()]);
                }
            }
        }
        assert_eq!(mapped, [9, 9, 9, 9, 4, 5, 0, 0, 7, 7, 7]);
        planned
            .geometry
            .insert((7, 3), (Arc::from(&[1u8, 2, 3][..]), 16));
        let arena_ptr = planned.arena.as_ptr();
        let staging_ptr = planned.staging.as_ptr();
        let mut spares = PlanSpares::default();
        spares.absorb_scene(&mut planned);
        assert!(planned.arena.is_empty() && planned.staging.is_empty());
        assert!(spares.arena.is_empty());
        assert_eq!(spares.arena.as_ptr(), arena_ptr);
        assert!(spares.staging.is_empty());
        assert_eq!(spares.staging.as_ptr(), staging_ptr);
        assert_eq!(planned.staging_len, 0);
        assert!(planned.staging_writes.is_empty());
        assert!(spares.staging_writes.is_empty());
        assert!(spares.draws.is_empty() && spares.textures.is_empty());
        assert!(spares.geometry.is_empty());
        assert!(spares.dynamic_packed.is_empty() && spares.dynamic_clamped.is_empty());
    }

    #[test]
    fn dedup_clear_empties_every_index_keeping_allocations() {
        let mut dedup = TextureDedup::default();
        dedup.identity.insert((1, 2, 3, 4, 5, 6), 0);
        dedup.direct.insert((1, 2, 3), 1);
        dedup.convert.insert(9, vec![2, 3]);
        dedup.self_window.insert(
            (
                4,
                4,
                0,
                ColourConvertSpec {
                    surface_base: 0,
                    colour_selector: 0,
                    descriptor_base: 0,
                    descriptor_selector: 0,
                    float_source: false,
                    src_offset: (0, 0),
                    byte_map: [0; 4],
                    float_output: false,
                },
                false,
                SelfWindowSource::Start,
            ),
            3,
        );
        dedup.depth.insert(
            (
                0,
                4,
                4,
                DepthSampleSpec {
                    plane: DepthPlane::Depth,
                    base_format: 0x12,
                    selector: 0,
                },
                7,
                1,
                false,
            ),
            4,
        );
        let identity_cap = dedup.identity.capacity();
        dedup.clear();
        assert!(dedup.identity.is_empty() && dedup.direct.is_empty());
        assert!(dedup.self_window.is_empty() && dedup.depth.is_empty());
        assert!(dedup.convert.is_empty());
        assert_eq!(dedup.identity.capacity(), identity_cap);
    }

    #[test]
    fn pipeline_index_hash_buckets_equal_keys_together() {
        let key = pipeline_key();
        // Equal content in fresh allocations: equality
        // holds and the bucket must too, or the index
        // would miss a pipeline the scan found.
        let twin = pipeline_key();
        assert!(key == twin);
        assert_eq!(key.index_hash(), twin.index_hash());
        // A differing scalar field lands elsewhere, so
        // buckets stay narrow.
        let mut other = pipeline_key();
        other.stencil[3] = 7;
        assert!(key != other);
        assert_ne!(key.index_hash(), other.index_hash());
        let mut other = pipeline_key();
        other.vertex_layout[0].2 = vk::Format::R8G8B8A8_UNORM;
        assert_ne!(key.index_hash(), other.index_hash());
    }

    #[test]
    fn alpha_single_blend_spellings_canonicalise_together() {
        // Creation spells the alpha equation's saturate
        // factor as one and its destination-alpha factors
        // as the stored channel, so those spellings and
        // the direct ones are one canonical key; the
        // colour equation an alpha-single target never
        // blends with drops whole.
        let mut saturate = pipeline_key();
        saturate.alpha_single = true;
        saturate.blend_state = [15, 1, 1, 11, 11, 10, 8];
        saturate.canonicalize();
        assert_eq!(saturate.blend_state, [1, 0, 1, 0, 0, 1, 6]);
        let mut direct = pipeline_key();
        direct.alpha_single = true;
        direct.blend_state = [15, 1, 1, 4, 5, 1, 6];
        direct.canonicalize();
        assert!(saturate == direct);
        assert_eq!(saturate.index_hash(), direct.index_hash());
        // A plain target keeps saturate in the colour
        // equation, where it scales by the saturate term,
        // and respells it one in the alpha equation, whose
        // saturate component is one: the two alpha
        // spellings are one canonical key, not two
        // pipelines.
        let mut plain = pipeline_key();
        plain.blend_state = [15, 1, 1, 10, 0, 10, 11];
        plain.canonicalize();
        assert_eq!(plain.blend_state, [15, 1, 1, 10, 0, 1, 1]);
    }
}
