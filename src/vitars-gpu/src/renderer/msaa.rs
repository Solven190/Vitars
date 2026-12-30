//! Multisample judgement, written from zero for the
//! refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! One place decides how a guest target's multisample
//! state reaches Vulkan:
//!
//! - the sample count: the guest mode names one, two or
//!   four samples and nothing else; the anti-aliasing
//!   setting may force one sample or a count of its own,
//!   except on a surface storing raw samples, whose
//!   stored grid is the guest count's own shape and
//!   keeps it. A scene drawing nothing is its clear at
//!   one sample, a depth-only pass captures no count and
//!   a raw64 surface rasterises single-sample, so none
//!   of those reads the setting or refuses on the mode;
//! - the stored grid: a raw multisample surface holds
//!   every sample in guest memory, 2x side by side and
//!   4x as a 2x2 block, sample order row-major. The
//!   expansion fills that grid from the multisampled
//!   attachment, the composition seed contracts it back
//!   per sample, and each refuses by name where the
//!   device cannot spell it exact rather than resolving
//!   into a grid the guest reads back per sample;
//! - the resolve: a multisampled colour attachment
//!   resolves into its single-sample image in the same
//!   pass, discarding its samples unless a split or an
//!   expansion preserves them, and the count must be one
//!   the colour format attaches at and every framebuffer
//!   attachment kind carries;
//! - the depth writeback shape: the guest depth and
//!   stencil planes hold the guest count's sample grid,
//!   so only a pass rasterised at that count (or at one
//!   sample, the spelling the off and raw64 paths land)
//!   writes them back; a forced count of its own is
//!   held back by name, never written at the wrong grid.
//!   The per-sample expansion planes and the guest
//!   encoding of the copied planes stand here too.
//!
//! Not yet, named: guest draws do not record through it
//! (pipeline creation and retained surfaces are later
//! slices) and no Vulkan handles live here; the caller
//! spells these verdicts into its create infos, passes
//! and barriers. The scale, adopt, self-window and
//! destination-input gates read the count judged here
//! but stand with their own slices. Sample order within the grid is
//! row-major, matching the Vulkan standard sample
//! positions' order; nothing documents the guest's own
//! order, so that mapping is an assumption, stated here
//! rather than buried.

use super::state::{ColourKind, DepthFormat, LoadOp, StoreOp};
use super::vertex::{Refusal, refuse};
use crate::vulkan::refusal::IneligibleReason;

/// The anti-aliasing setting one run names.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Setting {
    /// The guest count stands.
    #[default]
    Native,
    /// One sample everywhere.
    Off,
    /// Two samples where the stored picture allows it.
    Force2,
    /// Four samples where the stored picture allows it.
    Force4,
}

/// Judge one setting spelling. Only the named spellings
/// move the count; anything else, including absence
/// spelled empty, reads as native.
pub fn parse_setting(value: &str) -> Setting {
    match value.trim().to_ascii_lowercase().as_str() {
        "off" | "0" | "1" => Setting::Off,
        "2" | "msaa2x" | "2x" => Setting::Force2,
        "4" | "msaa4x" | "4x" => Setting::Force4,
        _ => Setting::Native,
    }
}

/// The setting a run stands under: the older
/// no-multisample diagnostic wins over the named
/// setting, so a diagnostic run can price MSAA off
/// without editing the setting row.
pub fn setting(no_multisample: bool, named: Option<&str>) -> Setting {
    if no_multisample {
        Setting::Off
    } else {
        named.map_or(Setting::Native, parse_setting)
    }
}

/// The guest count one multisample mode names, or
/// `None` where the mode has no exact spelling: 0 is
/// none, 1 is 2x, 2 is 4x, exactly.
pub fn guest_samples(mode: u32) -> Option<u32> {
    match mode {
        0 => Some(1),
        1 => Some(2),
        2 => Some(4),
        _ => None,
    }
}

/// The count one target rasterises at under `setting`,
/// or `None` where its guest mode has no exact
/// spelling. A forced count replaces the guest's only
/// where the stored picture stays the resolved image:
/// a surface storing raw samples (a multisampled mode
/// without the downscale resolve) keeps the guest
/// count, because its guest memory layout is that
/// count's grid and a different count would write the
/// wrong bytes at the wrong size.
pub fn sample_count(mode: u32, downscale: bool, setting: Setting) -> Option<u32> {
    let guest = guest_samples(mode)?;
    Some(match setting {
        Setting::Native => guest,
        Setting::Off => 1,
        Setting::Force2 | Setting::Force4 if guest > 1 && !downscale => guest,
        Setting::Force2 => 2,
        Setting::Force4 => 4,
    })
}

/// One count as its Vulkan sample-count flag word.
/// Only the counts [`sample_count`] names reach here;
/// anything else spells one sample rather than
/// refusing a second time.
pub fn sample_flag_word(samples: u32) -> u32 {
    match samples {
        2 => 2,
        4 => 4,
        _ => 1,
    }
}

/// Whether a sample-count mask carries `samples`. The
/// mask spells one bit per count, bit `count` itself,
/// as the depth sampled-count judgement already reads
/// it; a count outside the guest spellings names the
/// single-sample bit, as the flag spelling does.
pub fn counts_carry(mask: Option<u32>, samples: u32) -> bool {
    let bit = match samples {
        2 => 1 << 2,
        4 => 1 << 4,
        _ => 1 << 1,
    };
    mask.is_some_and(|mask| mask & bit != 0)
}

/// The facts one scene's sample count judges from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneSampleFacts {
    /// Whether any draw rasterises. A scene drawing
    /// nothing is exactly its clear at any count, so it
    /// stays single-sample and no diagnostic knob
    /// refuses a clear.
    pub draws_anything: bool,
    /// A depth-only pass captures no count for its
    /// absent target, and a forced count would invent
    /// per-sample depth no guest surface holds.
    pub depth_only: bool,
    /// A raw64 surface rasterises single-sample
    /// whatever the guest mode names.
    pub raw64: bool,
    pub guest_mode: u32,
    pub downscale: bool,
}

impl SceneSampleFacts {
    /// Judge the count whole, in the proven order.
    /// `diagnostic` answers whether a diagnostic knob
    /// stands and `setting` the anti-aliasing setting;
    /// each runs only where the facts before it still
    /// need it, so no knob is read for a clear and no
    /// setting is read where the count is already
    /// single-sample. An unknown guest mode refuses as
    /// `TargetMsaa` carrying the mode, rather than
    /// rasterising at an invented count.
    pub fn judge(
        self,
        diagnostic: impl FnOnce() -> bool,
        setting: impl FnOnce() -> Setting,
    ) -> Result<u32, Refusal> {
        if !self.draws_anything {
            return Ok(1);
        }
        if diagnostic() {
            return Err(refuse(IneligibleReason::DiagnosticKnob, 1));
        }
        if self.depth_only || self.raw64 {
            return Ok(1);
        }
        sample_count(self.guest_mode, self.downscale, setting())
            .ok_or_else(|| refuse(IneligibleReason::TargetMsaa, u64::from(self.guest_mode)))
    }
}

/// The count shape pricing reads for one target: one
/// for a raw64 surface, the setting's decision
/// otherwise, one where the guest mode is unknown and
/// planning refuses by name anyway.
pub fn priced_samples(raw64: bool, guest_mode: u32, downscale: bool, setting: Setting) -> u32 {
    if raw64 {
        1
    } else {
        sample_count(guest_mode, downscale, setting).unwrap_or(1)
    }
}

/// The stored-grid scale of a guest multisample mode:
/// 2x stores two samples side by side, 4x a 2x2 grid.
/// `None` for single-sample and unknown modes.
pub fn grid_scale_for_mode(mode: u32) -> Option<(u32, u32)> {
    match mode {
        1 => Some((2, 1)),
        2 => Some((2, 2)),
        _ => None,
    }
}

/// The stored-grid scale of a rasterisation count, the
/// same mapping by count.
pub fn grid_scale(samples: u32) -> (u32, u32) {
    match samples {
        2 => (2, 1),
        4 => (2, 2),
        _ => (1, 1),
    }
}

/// Where sample `sample` of a `samples`-count target
/// sits in its stored grid, row-major.
pub fn sample_offset(samples: u32, sample: u32) -> (u32, u32) {
    let (scale_x, _) = grid_scale(samples);
    (sample % scale_x, sample / scale_x)
}

/// The raster texel and sample one stored-grid texel
/// expands from.
pub fn expand_source(stored_x: u32, stored_y: u32, samples: u32) -> ((u32, u32), u32) {
    let (scale_x, scale_y) = grid_scale(samples);
    (
        (stored_x / scale_x, stored_y / scale_y),
        (stored_y % scale_y) * scale_x + (stored_x % scale_x),
    )
}

/// The stored-grid texel one raster sample contracts
/// from, the expansion's inverse.
pub fn contract_source(pixel_x: u32, pixel_y: u32, sample: u32, samples: u32) -> (u32, u32) {
    let (scale_x, scale_y) = grid_scale(samples);
    let (offset_x, offset_y) = sample_offset(samples, sample);
    (
        pixel_x.saturating_mul(scale_x).saturating_add(offset_x),
        pixel_y.saturating_mul(scale_y).saturating_add(offset_y),
    )
}

/// One target's multisample shape as the stored grid
/// judges it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetGrid {
    pub width: u32,
    pub height: u32,
    pub guest_mode: u32,
    pub downscale: bool,
    pub raw64: bool,
    pub setting: Setting,
}

impl TargetGrid {
    /// Whether the target stores raw samples in guest
    /// memory: a multisampled mode without the
    /// downscale resolve, actually rasterised
    /// multisampled. Anti-aliasing off forces one
    /// sample, so under it the surface is the resolved
    /// image; a forced count keeps the guest count
    /// here, so the raw grid is still the guest's. A
    /// raw64 surface rasterises single-sample either
    /// way.
    pub fn raw(self) -> bool {
        !self.downscale
            && grid_scale_for_mode(self.guest_mode).is_some()
            && sample_count(self.guest_mode, self.downscale, self.setting)
                .is_some_and(|samples| samples > 1)
            && !self.raw64
    }

    /// The extent the colour surface occupies in guest
    /// memory and in its retained image: the stored
    /// sample grid for a raw target, the raster extent
    /// otherwise.
    pub fn stored_extent(self) -> (u32, u32) {
        if self.raw() {
            let (scale_x, scale_y) = grid_scale_for_mode(self.guest_mode).expect("raw mode scales");
            (
                self.width.saturating_mul(scale_x),
                self.height.saturating_mul(scale_y),
            )
        } else {
            (self.width, self.height)
        }
    }
}

/// A scene's raw stored facts as planning holds them:
/// whether the pass is raw at all - a scene whose
/// draws all skip is exactly its clear, so its stored
/// grid is never written and the pass is not raw
/// whatever the target stores - and the stored extent
/// the pass plans at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoredGrid {
    pub raw: bool,
    pub width: u32,
    pub height: u32,
}

impl StoredGrid {
    pub fn assemble(target: TargetGrid, draws_anything: bool) -> Self {
        let raw = draws_anything && target.raw();
        let (width, height) = if raw {
            target.stored_extent()
        } else {
            (target.width, target.height)
        };
        Self { raw, width, height }
    }

    /// A raw stored grid is an image extent of its own:
    /// past the surface cap it refuses by name,
    /// carrying the larger axis. No empty-axis arm: the
    /// grid spells a target the extent gate already
    /// passed, scaled, so it is never empty here.
    pub fn judge_cap(self, cap: u32) -> Result<(), Refusal> {
        if self.width > cap || self.height > cap {
            Err(refuse(
                IneligibleReason::TargetMsaa,
                u64::from(self.width.max(self.height)),
            ))
        } else {
            Ok(())
        }
    }
}

/// A surface's guest byte extent at its stored shape,
/// saturating: guest dimensions are not yet
/// extent-checked here. The row pitch is the stride,
/// or the width where the stride names less than a
/// row.
pub fn surface_bytes(width: u32, height: u32, stride_px: u32, bytes_per_pixel: u64) -> u64 {
    u64::from(stride_px.max(width))
        .saturating_mul(u64::from(height))
        .saturating_mul(bytes_per_pixel)
}

/// What a raw pass does with its stored grid at the
/// end of the pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpandVerdict {
    /// No expansion: the pass is not raw, or its
    /// surface is not retained, so nothing reads the
    /// grid back per sample.
    Skip,
    /// The grid is retained but the colour format
    /// cannot sample per sample, so the raw grid
    /// cannot be kept exact and the scene refuses
    /// whole rather than resolving into it.
    Refuse,
    /// Expand the multisampled attachment per sample
    /// into the stored grid.
    Expand,
}

/// Judge the expansion whole. `sampled_counts_ok`
/// answers whether the device samples the colour
/// format at the guest count; it runs only where the
/// cheap facts still need the expansion, before the
/// sampled feature is judged, as the planner's chain
/// ordered them.
pub fn judge_expand(
    raw: bool,
    retain_colour: bool,
    sampled_feature: bool,
    sampled_counts_ok: impl FnOnce() -> bool,
) -> ExpandVerdict {
    if !raw || !retain_colour {
        return ExpandVerdict::Skip;
    }
    if sampled_counts_ok() && sampled_feature {
        ExpandVerdict::Expand
    } else {
        ExpandVerdict::Refuse
    }
}

/// Whether a raw composition seed refuses: it
/// contracts the stored grid per sample, naming its
/// sample index, so without sample-rate shading every
/// sample would load the same stored texel. A raw
/// clear needs no seed and still draws, and a pass
/// that is not raw seeds by the ordinary copy
/// whatever the device shades at. `sample_rate_shading`
/// runs only where the cheap facts still need the
/// seed.
pub fn seed_refuses(raw: bool, loads: bool, sample_rate_shading: impl FnOnce() -> bool) -> bool {
    raw && loads && !sample_rate_shading()
}

/// The expansion shader: a fullscreen triangle over
/// the stored extent loading each stored texel's own
/// sample out of the multisampled attachment.
pub fn expand_wgsl(samples: u32) -> String {
    let (scale_x, scale_y) = grid_scale(samples);
    format!(
        "@group(0) @binding(0) var grid_src: texture_multisampled_2d<f32>;\n\
         @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
         \x20   let corner = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n\
         \x20   return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);\n\
         }}\n\
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{\n\
         \x20   let stored = vec2<u32>(pos.xy);\n\
         \x20   let texel = vec2<i32>(stored / vec2<u32>({scale_x}u, {scale_y}u));\n\
         \x20   let sample = (stored.y % {scale_y}u) * {scale_x}u + (stored.x % {scale_x}u);\n\
         \x20   return textureLoad(grid_src, texel, sample);\n\
         }}\n"
    )
}

/// The resolve shader: a fullscreen triangle over the
/// raster extent averaging each stored grid block
/// whole, texel by texel with no filtering, so the
/// picture a presenter reads is the sample average
/// exact as a multisample resolve stores it.
pub fn resolve_wgsl(samples: u32) -> String {
    let (scale_x, scale_y) = grid_scale(samples);
    let mut loads = String::new();
    for y in 0..scale_y {
        for x in 0..scale_x {
            if !loads.is_empty() {
                loads.push_str(" + ");
            }
            loads.push_str(&format!(
                "textureLoad(grid_src, base + vec2<i32>({x}, {y}), 0)"
            ));
        }
    }
    format!(
        "@group(0) @binding(0) var grid_src: texture_2d<f32>;\n\
         @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
         \x20   let corner = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n\
         \x20   return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);\n\
         }}\n\
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{\n\
         \x20   let base = vec2<i32>(vec2<u32>(pos.xy) * vec2<u32>({scale_x}u, {scale_y}u));\n\
         \x20   return ({loads}) / {samples}.0;\n\
         }}\n"
    )
}

/// The multisample resolve shader: a fullscreen
/// triangle over the raster extent averaging the
/// attachment's own samples whole, so a raw picture
/// nobody reads per sample resolves without standing
/// its stored grid first. Gamma samples decode on
/// the load and encode on the store, as the grid
/// resolve spells them.
pub fn resolve_msaa_wgsl(samples: u32) -> String {
    let loads = (0..samples)
        .map(|sample| format!("textureLoad(grid_src, texel, {sample})"))
        .collect::<Vec<_>>()
        .join(" + ");
    format!(
        "@group(0) @binding(0) var grid_src: texture_multisampled_2d<f32>;\n\
         @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
         \x20   let corner = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n\
         \x20   return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);\n\
         }}\n\
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{\n\
         \x20   let texel = vec2<i32>(pos.xy);\n\
         \x20   return ({loads}) / {samples}.0;\n\
         }}\n"
    )
}

/// The composition-seed shader: a fullscreen triangle
/// over the raster extent loading the retained texel
/// exactly, no filtering inventing a colour the
/// retained image does not hold. A raw seed contracts
/// the stored grid, each sample loading its own
/// stored texel row-major; a resolved seed loads the
/// one texel into every sample. An alpha fix forces
/// the alpha lane its guest format never stored,
/// preserving the colour lanes; on raw64 words it
/// spells nothing and the raw pipeline stands.
pub fn contract_wgsl(
    samples: u32,
    raw: bool,
    colour: ColourKind,
    alpha_fix: bool,
    scale: u32,
) -> String {
    let alpha_fix = alpha_fix && colour != ColourKind::Raw64;
    let (scale_x, scale_y) = grid_scale(samples);
    let at = if scale > 1 {
        // The scaled seed: each retained texel becomes its
        // exact nearest block in the doubled attachment, no
        // filtering inventing a colour between texels.
        format!("vec2<i32>(vec2<u32>(pos.xy) / vec2<u32>({scale}u, {scale}u))")
    } else if raw {
        format!(
            "vec2<i32>(vec2<u32>(pos.xy) * vec2<u32>({scale_x}u, {scale_y}u) \
             + vec2<u32>(sample % {scale_x}u, sample / {scale_x}u))"
        )
    } else {
        "vec2<i32>(pos.xy)".to_string()
    };
    let sample_param = if raw {
        ", @builtin(sample_index) sample: u32"
    } else {
        ""
    };
    let (tex_ty, out_ty, load) = if colour == ColourKind::Raw64 {
        (
            "texture_2d<u32>",
            "vec2<u32>",
            format!("textureLoad(seed_src, {at}, 0).xy"),
        )
    } else if alpha_fix {
        (
            "texture_2d<f32>",
            "vec4<f32>",
            format!("vec4<f32>(textureLoad(seed_src, {at}, 0).rgb, 1.0)"),
        )
    } else {
        (
            "texture_2d<f32>",
            "vec4<f32>",
            format!("textureLoad(seed_src, {at}, 0)"),
        )
    };
    format!(
        "@group(0) @binding(0) var seed_src: {tex_ty};\n\
         @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
         \x20   let corner = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n\
         \x20   return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);\n\
         }}\n\
         @fragment fn fs(@builtin(position) pos: vec4<f32>{sample_param}) \
         -> @location(0) {out_ty} {{\n\
         \x20   return {load};\n\
         }}\n"
    )
}

/// The seed-crop shader: one earlier surface's
/// rectangle painted into the attachment samples it
/// covers, inside the guest pass over the base the
/// pass already holds - the adopted raw samples, or
/// the transparent zero a clear stood. A raw crop
/// names its sample, so each stored grid texel lands
/// in its own sample and a crop edge crossing a pixel
/// discards the samples outside it whole; a resolved
/// crop paints its texel into every sample alike, as
/// the seed contract it replaces spelled the resolved
/// picture. The rectangle rides push constants, so one
/// pipeline paints every crop shape.
pub fn crop_wgsl(samples: u32, raw: bool) -> String {
    let (scale_x, scale_y) = grid_scale(samples);
    let (grid, sample_param) = if raw {
        (
            format!(
                "vec2<u32>(pos.xy) * vec2<u32>({scale_x}u, {scale_y}u) \
                 + vec2<u32>(sample % {scale_x}u, sample / {scale_x}u)"
            ),
            ", @builtin(sample_index) sample: u32",
        )
    } else {
        ("vec2<u32>(pos.xy)".to_string(), "")
    };
    format!(
        "struct Crop {{ src: vec2<u32>, dst: vec2<u32>, size: vec2<u32> }}\n\
         @group(0) @binding(0) var crop_src: texture_2d<f32>;\n\
         var<immediate> crop: Crop;\n\
         @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
         \x20   let corner = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n\
         \x20   return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);\n\
         }}\n\
         @fragment fn fs(@builtin(position) pos: vec4<f32>{sample_param}) \
         -> @location(0) vec4<f32> {{\n\
         \x20   let grid = {grid};\n\
         \x20   if (any(grid < crop.dst) || any(grid >= crop.dst + crop.size)) {{\n\
         \x20       discard;\n\
         \x20   }}\n\
         \x20   return textureLoad(crop_src, vec2<i32>(crop.src + grid - crop.dst), 0);\n\
         }}\n"
    )
}

/// One pipeline's multisample spelling: the count it
/// rasterises at, whether it shades per sample, and
/// no alpha-to-coverage, which no guest state names.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultisampleSpelling {
    pub samples: u32,
    pub sample_shading: bool,
    pub min_sample_shading: f32,
    pub alpha_to_coverage: bool,
}

fn spelling(samples: u32, sample_shading: bool) -> MultisampleSpelling {
    MultisampleSpelling {
        samples,
        sample_shading,
        min_sample_shading: if sample_shading { 1.0 } else { 0.0 },
        alpha_to_coverage: false,
    }
}

/// The seed pipeline's multisample spelling: one
/// fragment per pixel writes every covered sample,
/// which is the seed; a raw seed names its sample, so
/// it shades once per sample.
pub fn contract_spelling(samples: u32, raw: bool) -> MultisampleSpelling {
    spelling(samples, raw)
}

/// The expansion pipeline's spelling: a single-sample
/// pass over the stored grid, each fragment loading
/// its own sample by index.
pub fn expand_spelling() -> MultisampleSpelling {
    spelling(1, false)
}

/// A guest draw's multisample spelling, judged whole:
/// the guest's exact count, and per-sample shading
/// only where the fragment names its sample - a
/// multisampled destination read the dual-source
/// lowering did not take, in a fragment that stands.
/// That read refuses as `DestinationBlend` where the
/// device cannot shade per sample, because every
/// sample would read the same texel. `sample_rate_shading`
/// runs only where the read needs it.
pub fn guest_spelling(
    samples: u32,
    reads_dest: bool,
    dual_source: bool,
    fragment_elided: bool,
    sample_rate_shading: impl FnOnce() -> bool,
) -> Result<MultisampleSpelling, Refusal> {
    let per_sample = samples > 1 && reads_dest && !dual_source && !fragment_elided;
    if per_sample && !sample_rate_shading() {
        return Err(refuse(
            IneligibleReason::DestinationBlend,
            u64::from(samples),
        ));
    }
    Ok(spelling(samples, per_sample))
}

/// Judge whether the framebuffer carries the count
/// whole. A multisample pass renders its colour
/// attachment and its resolve at the guest count, so
/// that count must be one the colour format attaches
/// at and one every framebuffer attachment kind
/// carries: colour and depth always, stencil only
/// where the depth format has a stencil plane to
/// attach. A single-sample pass asks none of it.
/// `colour_counts` answers the mask the device
/// attaches the colour format at, or `None` where it
/// cannot attach it at all; it runs only at a
/// multisample count, before the framebuffer limits
/// are judged, as the planner ordered it. Refusal is
/// `TargetMsaa` carrying the count.
pub fn judge_framebuffer(
    samples: u32,
    has_stencil: bool,
    colour_counts: impl FnOnce() -> Option<u32>,
    framebuffer_colour: u32,
    framebuffer_depth: u32,
    framebuffer_stencil: u32,
) -> Result<(), Refusal> {
    if samples <= 1 {
        return Ok(());
    }
    let carries = counts_carry(colour_counts(), samples)
        && counts_carry(Some(framebuffer_colour), samples)
        && counts_carry(Some(framebuffer_depth), samples)
        && (!has_stencil || counts_carry(Some(framebuffer_stencil), samples));
    if carries {
        Ok(())
    } else {
        Err(refuse(IneligibleReason::TargetMsaa, u64::from(samples)))
    }
}

/// The format features the colour attachment must
/// carry, judged up front so a device that cannot
/// serve the pass refuses whole instead of failing at
/// image creation: attach and read back always, blend
/// unless the colour is raw64 words, take the seeding
/// copy when composing - sampled as the seed texture
/// at a multisample count - and sample where a self
/// window converts out of it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColourFeatures {
    pub attach: bool,
    pub blend: bool,
    pub transfer_src: bool,
    pub transfer_dst: bool,
    pub sampled: bool,
}

pub fn required_colour_features(
    raw64: bool,
    loads: bool,
    samples: u32,
    self_window: bool,
) -> ColourFeatures {
    ColourFeatures {
        attach: true,
        blend: !raw64,
        transfer_src: true,
        transfer_dst: loads,
        sampled: (loads && samples > 1) || self_window,
    }
}

/// One colour-side attachment's operations. The
/// attachment rests in attachment layout at the pass
/// end for the caller's barriers either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttachmentOps {
    pub samples: u32,
    pub load: LoadOp,
    pub store: StoreOp,
    pub stencil_load: LoadOp,
    pub stencil_store: StoreOp,
    /// Whether the initial layout is the attachment
    /// layout (a load) or undefined (nothing prior is
    /// read).
    pub initial_attachment_layout: bool,
}

/// The multisample resolve target's spelling: the
/// single-sample image following colour and, where
/// one stands, depth in framebuffer order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolveAttachment {
    pub index: u32,
    pub ops: AttachmentOps,
}

/// The colour attachments one pass spells, or `None`
/// for a depth-only pass, which carries no colour at
/// all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColourAttachments {
    pub colour: AttachmentOps,
    pub resolve: Option<ResolveAttachment>,
}

/// Judge the colour and resolve operations whole.
/// Colour clears or loads, and stores only where a
/// reader touches the stored surface; a multisampled
/// colour attachment instead discards its samples and
/// resolves into the single-sample image, unless
/// `preserve` keeps them for a split or an expansion,
/// whatever the resolve store does. The resolve
/// overwrites every texel, so nothing loads into it;
/// it stores only where a reader touches the stored
/// colour. A depthless pass stands no depth
/// attachment, so the resolve follows colour alone.
pub fn colour_attachments(
    samples: u32,
    load_colour: bool,
    store_colour: bool,
    preserve: bool,
    depth_only: bool,
    depthless: bool,
) -> Option<ColourAttachments> {
    if depth_only {
        return None;
    }
    let multisampled = samples > 1;
    let colour = AttachmentOps {
        samples,
        load: if load_colour {
            LoadOp::Load
        } else {
            LoadOp::Clear
        },
        store: if (multisampled && preserve) || (!multisampled && store_colour) {
            StoreOp::Store
        } else {
            StoreOp::DontCare
        },
        stencil_load: LoadOp::DontCare,
        stencil_store: StoreOp::DontCare,
        initial_attachment_layout: load_colour,
    };
    let resolve = multisampled.then_some(ResolveAttachment {
        index: if depthless { 1 } else { 2 },
        ops: AttachmentOps {
            samples: 1,
            load: LoadOp::DontCare,
            store: if store_colour {
                StoreOp::Store
            } else {
                StoreOp::DontCare
            },
            stencil_load: LoadOp::DontCare,
            stencil_store: StoreOp::DontCare,
            initial_attachment_layout: false,
        },
    });
    Some(ColourAttachments { colour, resolve })
}

/// One scene's depth writeback, planned whole: the
/// guest planes it names and the stride their rows
/// land at. `width`/`height` are the stored extent
/// the planes hold: the sample grid where the pass
/// rasterised at the guest's multisample count, the
/// raster extent at one sample. `samples` is that
/// raster count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthWriteback {
    pub depth_addr: u32,
    pub stencil_addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_samples: u32,
    pub samples: u32,
    pub write_depth: bool,
    pub write_stencil: bool,
    /// The guest depth sample form, by `zlsControl`
    /// format field.
    pub guest_format: u32,
}

/// The target shape a depth writeback judges from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WritebackTarget {
    pub width: u32,
    pub height: u32,
    pub guest_mode: u32,
    pub downscale: bool,
    pub raw64: bool,
}

/// The facts one depth writeback judges from. The
/// `zlsControl` fields are the ones the guest surface
/// init packs: format at `0x07EEE000`, type at
/// `0x00011000` (0 is linear), stride in samples at
/// bits 10:3 as `stride / 32 - 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WritebackFacts {
    /// The caller's texel cap: a full-size surface is
    /// consumed on the GPU and reading it back every
    /// frame would stall for bytes no CPU reader walks.
    pub cap_texels: u32,
    /// Whether the scene's depth store stands at all,
    /// as the depth intent judges it.
    pub store_stands: bool,
    pub target: Option<WritebackTarget>,
    /// A depth-only pass names its extent through the
    /// depth surface alone and rasterises at one
    /// sample: the capture carries no count for it.
    pub depth_only_extent: Option<(u32, u32)>,
    pub setting: Setting,
    pub zls_control: u32,
    pub depth_addr: u32,
    pub stencil_addr: u32,
}

/// What one scene's depth writeback verdict is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Writeback {
    Plan(DepthWriteback),
    /// Rasterised at a forced count of its own, where
    /// the guest planes hold the guest count's grid:
    /// no exact spelling at that grid, held back by
    /// name rather than written wrong.
    HeldBack {
        depth_addr: u32,
        samples: u32,
        guest_samples: u32,
    },
    /// No writeback this shape spells.
    None,
}

/// Judge the depth writeback whole. Every published
/// format qualifies in its own sample form and only
/// linear, at a stride covering the pass, within the
/// texel cap. The guest planes hold the guest count's
/// sample grid whatever the colour surface stores, so
/// only a pass rasterised at that count spells them
/// exact; one sample (the setting off, a raw64
/// surface) keeps the raster-extent writeback those
/// paths already land.
pub fn judge_writeback(facts: &WritebackFacts) -> Writeback {
    if facts.cap_texels == 0 || !facts.store_stands {
        return Writeback::None;
    }
    let (extent, guest, samples) = match facts.target {
        Some(target) => {
            let Some(guest) = guest_samples(target.guest_mode) else {
                return Writeback::None;
            };
            let samples = priced_samples(
                target.raw64,
                target.guest_mode,
                target.downscale,
                facts.setting,
            );
            ((target.width, target.height), guest, samples)
        }
        None => match facts.depth_only_extent {
            Some(extent) => (extent, 1, 1),
            None => return Writeback::None,
        },
    };
    if samples > 1 && samples != guest {
        return Writeback::HeldBack {
            depth_addr: facts.depth_addr,
            samples,
            guest_samples: guest,
        };
    }
    let (scale_x, scale_y) = grid_scale(samples);
    let (width, height) = (
        extent.0.saturating_mul(scale_x),
        extent.1.saturating_mul(scale_y),
    );
    if width == 0
        || height == 0
        || u64::from(width).saturating_mul(u64::from(height)) > u64::from(facts.cap_texels)
        || facts.zls_control & 0x0001_1000 != 0
    {
        return Writeback::None;
    }
    let stride_samples = (((facts.zls_control >> 3) & 0xff) + 1) * 32;
    if stride_samples < width {
        return Writeback::None;
    }
    let guest_format = facts.zls_control & 0x07EE_E000;
    let (write_depth, write_stencil) = match guest_format {
        // DF32, DF32M, D16: depth alone.
        0x0004_4000 | 0x000C_C000 | 0x0244_4000 => (true, false),
        // DF32_S8, DF32M_S8: depth beside a stencil plane.
        0x0006_6000 | 0x000E_E000 => (true, facts.stencil_addr != 0),
        // S8D24: stencil packed over depth in one word.
        0x0126_6000 => (true, true),
        // S8: stencil alone, in its own plane.
        0x0002_2000 if facts.stencil_addr != 0 => (false, true),
        _ => return Writeback::None,
    };
    Writeback::Plan(DepthWriteback {
        depth_addr: facts.depth_addr,
        stencil_addr: facts.stencil_addr,
        width,
        height,
        stride_samples,
        samples,
        write_depth,
        write_stencil,
        guest_format,
    })
}

/// One plane of an expanded multisample depth
/// writeback: the exact format its single-sample
/// image attaches, the buffer range its copy lands
/// in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpandedPlane {
    pub depth: bool,
    /// The Vulkan format word the expansion attaches.
    pub format_word: u32,
    pub texel_bytes: u64,
    pub offset: u64,
}

/// The expanded planes whole, depth first, and the
/// buffer size their copies land in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthExpand {
    pub depth: Option<ExpandedPlane>,
    pub stencil: Option<ExpandedPlane>,
    pub total_bytes: u64,
}

/// Why a multisampled depth writeback expansion is
/// held back: the surface stays retained on the GPU,
/// named once, never half-written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpandHeldBack {
    /// The stored extent is past the device's frame
    /// limit, so no expansion image can frame it.
    ExtentPastDevice,
    /// The retained format cannot sample per sample.
    CannotSamplePerSample,
    /// No exact expansion format attaches, naming
    /// which planes found one.
    NoExactFormat { depth: bool, stencil: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthExpandVerdict {
    Expand(DepthExpand),
    HeldBack(ExpandHeldBack),
}

/// Judge the per-sample depth expansion whole. Depth
/// expands as exact f32 window depth and stencil as
/// its byte, so the guest encoding the single-sample
/// copy feeds spells every format the same: the tight
/// format where the device attaches it, the wide one
/// whose first lane carries the same value otherwise.
/// `attachable` answers whether a format word carries
/// the colour-attachment feature.
pub fn judge_depth_expand(
    plan: &DepthWriteback,
    extent_fits: bool,
    sampleable: bool,
    attachable: impl Fn(u32) -> bool,
) -> DepthExpandVerdict {
    if !extent_fits {
        return DepthExpandVerdict::HeldBack(ExpandHeldBack::ExtentPastDevice);
    }
    if !sampleable {
        return DepthExpandVerdict::HeldBack(ExpandHeldBack::CannotSamplePerSample);
    }
    // R32_SFLOAT then RGBA32F; R8_UNORM then RGBA8.
    let choose = |candidates: [(u32, u64); 2]| {
        candidates
            .into_iter()
            .find(|(format, _)| attachable(*format))
    };
    let depth_out = plan.write_depth.then(|| choose([(100, 4), (109, 16)]));
    let stencil_out = plan.write_stencil.then(|| choose([(9, 1), (37, 4)]));
    if depth_out == Some(None) || stencil_out == Some(None) {
        return DepthExpandVerdict::HeldBack(ExpandHeldBack::NoExactFormat {
            depth: depth_out.is_some_and(|out| out.is_some()),
            stencil: stencil_out.is_some_and(|out| out.is_some()),
        });
    }
    let texels = u64::from(plan.width) * u64::from(plan.height);
    let mut offset = 0u64;
    let mut plane = |depth: bool, out: Option<(u32, u64)>| {
        out.map(|(format_word, texel_bytes)| {
            let placed = ExpandedPlane {
                depth,
                format_word,
                texel_bytes,
                offset,
            };
            offset += (texels * texel_bytes).div_ceil(4) * 4;
            placed
        })
    };
    let depth = plane(true, depth_out.flatten());
    let stencil = plane(false, stencil_out.flatten());
    DepthExpandVerdict::Expand(DepthExpand {
        depth,
        stencil,
        total_bytes: offset.max(16),
    })
}

/// The depth expansion shader for one plane: a
/// fullscreen triangle over the stored extent loading
/// each stored texel's own sample. Depth binds at 0
/// and stencil at 1, as the conversion spelling
/// declares; the lane written is the exact value, the
/// rest of the texel the identity the encoding reads
/// past.
pub fn depth_expand_wgsl(samples: u32, depth: bool) -> String {
    let (scale_x, scale_y) = grid_scale(samples);
    let (binding, declaration, lane) = if depth {
        (
            0,
            if samples > 1 {
                "texture_depth_multisampled_2d"
            } else {
                "texture_depth_2d"
            },
            "textureLoad(plane_src, texel, sample)",
        )
    } else {
        (
            1,
            if samples > 1 {
                "texture_multisampled_2d<u32>"
            } else {
                "texture_2d<u32>"
            },
            "f32(textureLoad(plane_src, texel, sample).r) / 255.0",
        )
    };
    format!(
        "@group(0) @binding({binding}) var plane_src: {declaration};\n\
         @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
         \x20   let corner = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n\
         \x20   return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);\n\
         }}\n\
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{\n\
         \x20   let stored = vec2<u32>(pos.xy);\n\
         \x20   let texel = vec2<i32>(stored / vec2<u32>({scale_x}u, {scale_y}u));\n\
         \x20   let sample = (stored.y % {scale_y}u) * {scale_x}u + (stored.x % {scale_x}u);\n\
         \x20   return vec4<f32>({lane}, 0.0, 0.0, 1.0);\n\
         }}\n"
    )
}

/// Bytes one depth-aspect copy texel of `format`
/// occupies in a buffer.
pub fn depth_copy_texel_bytes(format: DepthFormat) -> u64 {
    match format {
        DepthFormat::D16 => 2,
        _ => 4,
    }
}

/// Encode copied depth and stencil planes into the
/// guest sample form `guest_format` names, or `None`
/// where the copied lengths or the format spell no
/// exact encoding. Window depth is read from
/// whichever aspect copy the device format produced;
/// a stored depth is never negative, so the DF32M
/// mask bit in the sign position reads clear, as the
/// sample conversion already spells it.
pub fn encode_guest_depth(
    guest_format: u32,
    source: DepthFormat,
    copied_depth: &[u8],
    copied_stencil: &[u8],
    texels: usize,
) -> Option<Vec<u8>> {
    let mut window = Vec::with_capacity(texels);
    match source {
        DepthFormat::D32S8 | DepthFormat::D32 => {
            if copied_depth.len() != texels.checked_mul(4)? {
                return None;
            }
            for word in copied_depth.chunks_exact(4) {
                window.push(f32::from_le_bytes(word.try_into().ok()?));
            }
        }
        DepthFormat::D24S8 => {
            if copied_depth.len() != texels.checked_mul(4)? {
                return None;
            }
            for word in copied_depth.chunks_exact(4) {
                let depth = u32::from_le_bytes(word.try_into().ok()?) & 0x00ff_ffff;
                window.push(depth as f32 / 16_777_215.0);
            }
        }
        DepthFormat::D16 => {
            if copied_depth.len() != texels.checked_mul(2)? {
                return None;
            }
            for word in copied_depth.chunks_exact(2) {
                let depth = u16::from_le_bytes(word.try_into().ok()?);
                window.push(depth as f32 / 65_535.0);
            }
        }
    }
    let mut out = Vec::new();
    match guest_format {
        // DF32/DF32M and their _S8 pair: f32 window depth.
        0x0004_4000 | 0x000C_C000 | 0x0006_6000 | 0x000E_E000 => {
            out.reserve(texels.checked_mul(4)?);
            for depth in window {
                out.extend_from_slice(&depth.to_le_bytes());
            }
        }
        // S8D24: the stencil byte over a 24-bit depth.
        0x0126_6000 => {
            if copied_stencil.len() != texels {
                return None;
            }
            out.reserve(texels.checked_mul(4)?);
            for (depth, stencil) in window.iter().zip(copied_stencil) {
                let depth24 = (depth.clamp(0.0, 1.0) * 16_777_215.0).round() as u32;
                out.extend_from_slice(&((u32::from(*stencil) << 24) | depth24).to_le_bytes());
            }
        }
        // D16: a 16-bit integer depth.
        0x0244_4000 => {
            out.reserve(texels.checked_mul(2)?);
            for depth in window {
                let depth16 = (depth.clamp(0.0, 1.0) * 65_535.0).round() as u16;
                out.extend_from_slice(&depth16.to_le_bytes());
            }
        }
        _ => return None,
    }
    Some(out)
}

/// One guest depth or stencil plane's byte extent at
/// a sample count, saturating, one sample where the
/// count names none.
pub fn plane_bytes(width: u32, height: u32, samples: u32, bytes_per_texel: u64) -> u64 {
    u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(u64::from(samples.max(1)))
        .saturating_mul(bytes_per_texel)
}

#[cfg(test)]
#[path = "msaa_dual_run_test.rs"]
mod dual_run_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_setting_moves_only_where_the_grid_allows() {
        assert_eq!(parse_setting(" 2X "), Setting::Force2);
        assert_eq!(parse_setting("whatever"), Setting::Native);
        assert_eq!(setting(true, Some("4")), Setting::Off);
        assert_eq!(setting(false, None), Setting::Native);
        // Raw storage keeps the guest count under a
        // forced setting; the downscale resolve takes it.
        assert_eq!(sample_count(1, false, Setting::Force4), Some(2));
        assert_eq!(sample_count(1, true, Setting::Force4), Some(4));
        assert_eq!(sample_count(2, false, Setting::Off), Some(1));
        assert_eq!(sample_count(3, true, Setting::Off), None);
        assert_eq!(priced_samples(true, 2, false, Setting::Native), 1);
        assert_eq!(priced_samples(false, 3, false, Setting::Native), 1);
    }

    #[test]
    fn a_clear_and_a_depth_only_pass_read_nothing() {
        let facts = SceneSampleFacts {
            draws_anything: false,
            depth_only: false,
            raw64: false,
            guest_mode: 3,
            downscale: false,
        };
        let judged = facts.judge(
            || panic!("no knob for a clear"),
            || panic!("no setting for a clear"),
        );
        assert_eq!(judged, Ok(1));
        let drawing = SceneSampleFacts {
            draws_anything: true,
            ..facts
        };
        assert_eq!(
            drawing.judge(|| true, || panic!("knob first")),
            Err(Refusal {
                reason: IneligibleReason::DiagnosticKnob,
                detail: 1,
            })
        );
        assert_eq!(
            drawing
                .judge(|| false, || Setting::Native)
                .expect_err("unknown mode")
                .detail,
            3
        );
    }

    #[test]
    fn the_grid_expands_and_contracts_as_inverses() {
        for samples in [1u32, 2, 4] {
            let (scale_x, scale_y) = grid_scale(samples);
            for pixel_y in 0..3 {
                for pixel_x in 0..5 {
                    for sample in 0..samples {
                        let stored = contract_source(pixel_x, pixel_y, sample, samples);
                        assert_eq!(
                            expand_source(stored.0, stored.1, samples),
                            ((pixel_x, pixel_y), sample)
                        );
                        assert!(stored.0 < 5 * scale_x && stored.1 < 3 * scale_y);
                    }
                }
            }
        }
        let target = TargetGrid {
            width: 360,
            height: 204,
            guest_mode: 2,
            downscale: false,
            raw64: false,
            setting: Setting::Native,
        };
        assert_eq!(target.stored_extent(), (720, 408));
        assert_eq!(
            StoredGrid::assemble(target, false),
            StoredGrid {
                raw: false,
                width: 360,
                height: 204,
            }
        );
        assert!(StoredGrid::assemble(target, true).judge_cap(4096).is_ok());
    }

    #[test]
    fn the_resolve_discards_samples_unless_preserved() {
        let judged =
            colour_attachments(4, false, true, false, false, false).expect("colour stands");
        assert_eq!(judged.colour.store, StoreOp::DontCare);
        let resolve = judged.resolve.expect("resolve stands");
        assert_eq!(resolve.index, 2);
        assert_eq!(resolve.ops.store, StoreOp::Store);
        let preserved =
            colour_attachments(4, false, false, true, false, true).expect("colour stands");
        assert_eq!(preserved.colour.store, StoreOp::Store);
        assert_eq!(preserved.resolve.expect("resolve").index, 1);
        assert_eq!(
            preserved.resolve.expect("resolve").ops.store,
            StoreOp::DontCare
        );
        assert!(colour_attachments(4, false, true, false, true, false).is_none());
        assert!(
            colour_attachments(1, true, true, false, false, false)
                .expect("colour")
                .resolve
                .is_none()
        );
    }

    #[test]
    fn a_forced_count_holds_the_depth_writeback_back() {
        let facts = WritebackFacts {
            cap_texels: 65536,
            store_stands: true,
            target: Some(WritebackTarget {
                width: 8,
                height: 4,
                guest_mode: 2,
                downscale: true,
                raw64: false,
            }),
            depth_only_extent: None,
            setting: Setting::Force2,
            zls_control: 0x0006_6000 | (0 << 3),
            depth_addr: 0x4000,
            stencil_addr: 0x8000,
        };
        assert_eq!(
            judge_writeback(&facts),
            Writeback::HeldBack {
                depth_addr: 0x4000,
                samples: 2,
                guest_samples: 4,
            }
        );
        let native = WritebackFacts {
            setting: Setting::Native,
            ..facts
        };
        match judge_writeback(&native) {
            Writeback::Plan(plan) => {
                assert_eq!((plan.width, plan.height, plan.samples), (16, 8, 4));
                assert!(plan.write_depth && plan.write_stencil);
            }
            other => panic!("native plan stands: {other:?}"),
        }
    }
}
