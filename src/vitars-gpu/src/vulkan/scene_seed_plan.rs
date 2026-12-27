//! The overlap seed a pass start owes earlier surfaces. Recorded split of `scene.rs` (the restructure's seed sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::VulkanError;
use super::scene_byte_view_plan::ByteViewPart;
use super::scene_byte_view_plan::guest_decode_parts_judged;
use super::scene_byte_view_plan::guest_decode_spec;
use super::scene_convert_bind::decode_range_fits;
use super::scene_convert_plan::convert_spec;
use super::scene_convert_support::ConvertSupport;
use super::scene_overlay_cover::OverlayVerdict;
use super::scene_overlay_cover::surface_tight_intersects_descriptor;
use super::scene_overlay_seed::overlay_seed_bytes_judged;
use super::scene_plan::SeedPlan;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::colour_surface_overlaps;
use super::scene_plan_shape::raw_msaa;
use super::scene_plan_shape::scene_samples;
use super::scene_plan_shape::stored_extent;
use super::scene_plan_shape::target_bytes;
use super::scene_plan_surface::ByteCopy;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_surface::ColourRef;
use super::scene_plan_surface::GuestDecodeSpec;
use super::scene_plan_surface::GuestEncodeSpec;
use super::scene_retained_colour::LiveColour;
use super::scene_shape_detail::note_once_bit;
use super::scene_shape_detail::surface_detail;
use super::scene_shape_detail::target_shape;
use super::scene_target_spelling::descriptor_is_wide;
use super::scene_target_spelling::target_descriptor;
use super::translate::ColourKind;
use ash::vk;
use std::sync::Arc;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::RttTarget;
use vitars_platform::gpu::TexelSeam;
use vitars_platform::gpu::Texels;

/// Whether `surface` is the exact surface `target`
/// names again: the composition the GPU image seeds
/// whole, with no overlay reinterpretation.
fn exact_identity(surface: TargetSurface, target: &RttTarget) -> bool {
    let (width, height) = stored_extent(target);
    surface.addr == target.data_addr
        && surface.width == width
        && surface.height == height
        && surface.stride_px == target.stride_px
        && surface.format == target.format
        && surface.gamma == target.gamma
}

/// What a pass's start owes the earlier surfaces:
/// nothing, where no surface wrote into its tight rows
/// past the exact image; a seed where one did, the
/// same-extent reformat alone exempt from refusing
/// where no seed spells exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SeedNeed {
    None,
    Exempt,
    Required,
}

/// The descriptor spelling `target`'s tight rows alone,
/// at its guest pitch and texel width, whatever its
/// format mapping: the rows a writer must touch to
/// change what the pass loads.
fn target_tight_descriptor(target: &RttTarget) -> GxmTexture {
    let bpp = crate::gpu_state::gxm_color_bytes_per_pixel(target.format).unwrap_or(4);
    let (width, height) = stored_extent(target);
    GxmTexture {
        key: 0,
        data_addr: target.data_addr,
        width,
        height,
        faces: 1,
        rgba: Texels::ready(Vec::new()),
        texel: if bpp == 8 {
            TexelSeam::Rgba16Float
        } else {
            TexelSeam::Rgba8
        },
        base_format: match bpp {
            1 => 0x00,
            2 => 0x02,
            3 => 0x98,
            8 => 0x1b,
            _ => 0x0c,
        },
        swizzle: 0,
        guest_bytes_unwritten: false,
        row_bytes: target.stride_px.max(width).saturating_mul(bpp),
        min_filter_linear: false,
        mag_filter_linear: false,
        addr_mode_u: 2,
        addr_mode_v: 2,
        lod_min: 0,
        gamma: target.gamma,
        levels: 1,
        mip_filter: 0,
        compressed: None,
        raw: None,
        planar_yuv: None,
        guest_mips: None,
    }
}

/// The seed judgement the chain start reads, over the
/// earlier surfaces that drew, in pass
/// order with their standing. Only a tight-row write
/// counts: a neighbour overlapping in pitch padding
/// alone wrote nothing the target reads, so the exact
/// or retained start stands and no seed supersedes it.
/// A writer the latest exact surface already composed
/// over is held by that image; a writer after it, or a
/// superseded surface whose bytes a store replaced
/// with no exact image after it, is not. The
/// same-extent reformat is exempt: it clears or loads
/// its own retained image, never composing onto the
/// earlier kind's bytes and never seeds. Every other
/// tight writer requires the seed.
fn seed_need(target: &RttTarget, earlier: &[(TargetSurface, bool)]) -> SeedNeed {
    let tight = target_tight_descriptor(target);
    let latest_exact = earlier
        .iter()
        .rposition(|(surface, standing)| *standing && exact_identity(*surface, target));
    let mut need = SeedNeed::None;
    for at in 0..earlier.len() {
        match seed_writer(target, earlier, at, &tight, latest_exact) {
            Some(true) => {
                if need == SeedNeed::None {
                    need = SeedNeed::Exempt;
                }
            }
            Some(false) => return SeedNeed::Required,
            None => {}
        }
    }
    need
}

/// Whether the earlier surface at `at` wrote into the
/// target's tight rows on the seed judgement's terms -
/// `Some(reformat)` where it did, the same-extent
/// reformat marked - or `None` where the exact image
/// already holds it or its rows never touch. Shared by
/// the judgement and the detail that names its
/// claimers, so the log cannot name a writer the
/// judgement did not read.
fn seed_writer(
    target: &RttTarget,
    earlier: &[(TargetSurface, bool)],
    at: usize,
    tight: &GxmTexture,
    latest_exact: Option<usize>,
) -> Option<bool> {
    let (surface, standing) = &earlier[at];
    if *standing && exact_identity(*surface, target) {
        return None;
    }
    if latest_exact.is_some_and(|exact| at < exact) {
        return None;
    }
    // Tight rows sit inside priced ranges, so a
    // priced miss is a tight miss without walking
    // rows: the steady pass pays the cheap test.
    if !colour_surface_overlaps(target.data_addr, target_bytes(target), surface) {
        return None;
    }
    if !surface_tight_intersects_descriptor(tight, surface) {
        return None;
    }
    let (stored_width, stored_height) = stored_extent(target);
    Some(
        surface.addr == target.data_addr
            && surface.width == stored_width
            && surface.height == stored_height
            && surface.stride_px == target.stride_px,
    )
}

/// The earlier surfaces that wrote into the target's
/// tight rows, in detail: each whole with its standing,
/// its delta from the target, and whether it is the
/// exempt reformat - the claimers a seed refusal used
/// to leave unnamed beside the later target alone.
/// Formatted only where a log line is actually taken.
pub(crate) fn seed_claimer_detail(target: &RttTarget, earlier: &[(TargetSurface, bool)]) -> String {
    let tight = target_tight_descriptor(target);
    let latest_exact = earlier
        .iter()
        .rposition(|(surface, standing)| *standing && exact_identity(*surface, target));
    let mut named: Vec<String> = Vec::new();
    let mut total = 0usize;
    for at in 0..earlier.len() {
        let Some(reformat) = seed_writer(target, earlier, at, &tight, latest_exact) else {
            continue;
        };
        total += 1;
        if named.len() < 4 {
            let (surface, standing) = &earlier[at];
            named.push(format!(
                "[{} standing {} delta {} reformat {}]",
                surface_detail(surface),
                standing,
                i64::from(target.data_addr) - i64::from(surface.addr),
                reformat
            ));
        }
    }
    format!("claimers {total} [{}]", named.join(" "))
}

/// The standing overlay a seed would compose from, in
/// detail, for the same log lines.
pub(crate) fn standing_detail(earlier: &[(TargetSurface, bool)]) -> String {
    let standing: Vec<String> = earlier
        .iter()
        .filter(|(_, standing)| *standing)
        .take(4)
        .map(|(surface, _)| surface_detail(surface))
        .collect();
    format!(
        "standing {} [{}]",
        earlier.iter().filter(|(_, standing)| *standing).count(),
        standing.join(" ")
    )
}

/// What the overlap seed concluded: no seed owed, the
/// seed's bytes, or a required seed no spelling serves,
/// which refuses the chain rather than rendering the
/// stale exact, retained or cleared start.
#[derive(Debug)]
pub(crate) enum OverlapSeed {
    NotNeeded,
    Bytes(Arc<[u8]>),
    Refused,
}

#[cfg(test)]
impl OverlapSeed {
    pub(crate) fn bytes(self) -> Option<Arc<[u8]>> {
        match self {
            OverlapSeed::Bytes(bytes) => Some(bytes),
            _ => None,
        }
    }
}

/// One pass start's seed judgement, spelled once and
/// carried through its seed stages: what the start
/// owes the earlier surfaces, those surfaces with
/// their standing, and the overlay covers verdict
/// over the target descriptor and the standing
/// surfaces in pass order. The GPU seed judges exact
/// coverage from the verdict and its decode parts
/// answer from it; where the GPU seed misses, the
/// CPU seed behind it answers its exact judgement
/// and its seed bytes from the same spelling, so no
/// stage re-judges the need or re-spells the covers
/// verdict a stage before it proved. The standing
/// surfaces do not move between the stages: the GPU
/// seed reads the live slots whole and the CPU seed
/// only fills their CPU bytes.
pub(crate) struct SeedJudgement {
    pub(crate) need: SeedNeed,
    pub(crate) earlier: Vec<(TargetSurface, bool)>,
    pub(crate) verdict: OverlayVerdict,
}

impl SeedJudgement {
    pub(crate) fn new(target: &RttTarget, live: &[LiveColour]) -> Self {
        let earlier: Vec<(TargetSurface, bool)> = live
            .iter()
            .map(|slot| (slot.surface, slot.standing))
            .collect();
        Self {
            need: seed_need(target, &earlier),
            earlier,
            verdict: OverlayVerdict::default(),
        }
    }
}

/// The CPU seed for a pass whose tight rows an earlier
/// surface wrote: the standing overlay's bytes under
/// the target's own descriptor, materialising only the
/// standing slots its tight rows touch. Only a required
/// seed is taken: an exempt same-extent reformat loads
/// its own retained image, never the earlier kind's
/// bytes reinterpreted under the new format, and never
/// pays a mid-chain materialisation for them. A
/// required seed that does not spell refuses.
#[cfg(test)]
pub(crate) fn overlap_seed(
    target: &RttTarget,
    live: &mut [LiveColour],
    materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
) -> Result<OverlapSeed, VulkanError> {
    overlap_seed_judged(
        target,
        live,
        &mut SeedJudgement::new(target, live),
        materialize,
    )
}

/// The CPU seed answering from the pass start's
/// carried judgement: the need it judged and the
/// covers verdict its GPU seed spelled, where it
/// spelled one.
pub(crate) fn overlap_seed_judged(
    target: &RttTarget,
    live: &mut [LiveColour],
    judgement: &mut SeedJudgement,
    materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
) -> Result<OverlapSeed, VulkanError> {
    let need = judgement.need;
    if need != SeedNeed::Required {
        return Ok(OverlapSeed::NotNeeded);
    }
    // One line a class a process, on a bit: the seeded
    // path is eligible and steady, so it formats and
    // locks nothing after the first.
    let unavailable = |judgement: &SeedJudgement, bit: u32, class: &'static str| {
        note_once_bit(bit, || {
            format!(
                "overlay seed unavailable class {} need {:?} target [{}] {} {}",
                class,
                need,
                target_shape(target),
                seed_claimer_detail(target, &judgement.earlier),
                standing_detail(&judgement.earlier)
            )
        });
        OverlapSeed::Refused
    };
    let Some(descriptor) = target_descriptor(target) else {
        return Ok(unavailable(judgement, 1, "descriptor-unmapped"));
    };
    let standing: Vec<usize> = live
        .iter()
        .enumerate()
        .filter(|(_, slot)| slot.standing)
        .map(|(index, _)| index)
        .collect();
    let standing_surfaces: Vec<TargetSurface> =
        standing.iter().map(|&index| live[index].surface).collect();
    if !judgement
        .verdict
        .covers(&descriptor, &standing_surfaces, &[])
    {
        return Ok(unavailable(judgement, 2, "not-exact"));
    }
    let mut needed: Vec<usize> = Vec::new();
    for &index in &standing {
        if surface_tight_intersects_descriptor(&descriptor, &live[index].surface)
            && live[index].cpu.is_none()
        {
            if live[index].gpu.is_none() {
                return Ok(unavailable(judgement, 3, "no-image"));
            }
            needed.push(index);
        }
    }
    if !needed.is_empty() {
        let colours: Vec<ColourRef> = needed
            .iter()
            .map(|&index| live[index].gpu.expect("checked above"))
            .collect();
        for (&index, bytes) in needed.iter().zip(materialize(&colours)?) {
            live[index].cpu = Some(bytes);
        }
    }
    let surfaces: Vec<(TargetSurface, &[u8])> = standing
        .iter()
        .map(|&index| {
            (
                live[index].surface,
                live[index].cpu.as_deref().unwrap_or(&[]),
            )
        })
        .collect();
    let Some(bytes) = overlay_seed_bytes_judged(target, &surfaces, &mut judgement.verdict) else {
        return Ok(unavailable(judgement, 4, "bytes-refused"));
    };
    note_once_bit(0, || {
        format!(
            "overlay seed need {:?} target [{}] {} {}",
            need,
            target_shape(target),
            seed_claimer_detail(target, &judgement.earlier),
            standing_detail(&judgement.earlier)
        )
    });
    Ok(OverlapSeed::Bytes(bytes.into()))
}

/// The scratch parts a judged byte space lands
/// through, each part's retained image beside it, or
/// `None` where a part has no GPU image or an encode
/// part the device cannot carry: no encode support, a
/// source no sampled view spells, an extent the
/// dispatch cannot name whole, or a pipeline the cache
/// cannot build - `encode_ready` probes it here, where
/// the CPU overlay can still answer. An identity copy
/// keeps its old judgement whole, extent included.
pub(crate) fn byte_copies(
    parts: &[ByteViewPart],
    gpus: &[Option<ColourRef>],
    support: ConvertSupport,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
) -> Option<Vec<ByteCopy>> {
    let mut copies = Vec::with_capacity(parts.len());
    for part in parts {
        let source = gpus[part.index]?;
        if let Some(spec) = part.encode {
            let pitch_bytes = u64::from(part.pitch_px) * u64::from(part.guest_bpp);
            let end = part.shift
                + u64::from(part.rows.saturating_sub(1)) * pitch_bytes
                + u64::from(part.width) * u64::from(part.guest_bpp);
            if !support.byte_encode
                || (spec.raw_halves
                    && (!support.byte_encode_raw
                        || source.sample_views[1] == vk::ImageView::null()))
                || !source.sampleable
                || (source.kind == ColourKind::Srgb8
                    && source.present_view == vk::ImageView::null())
                || source.width != part.width
                || part.rows > source.height
                || pitch_bytes > u64::from(u32::MAX)
                || end > u64::from(u32::MAX)
                || u64::from(part.width) * u64::from(part.rows) > 65_535 * 64
                || !encode_ready(spec)
            {
                return None;
            }
        }
        copies.push(ByteCopy {
            source,
            guest_bpp: part.guest_bpp,
            pitch_px: part.pitch_px,
            rows: part.rows,
            shift: part.shift,
            encode: part.encode,
        });
    }
    Some(copies)
}

/// The GPU spelling of a required overlap seed, where
/// one serves it exactly: the one touching surface
/// converted through its guest encode and the target
/// descriptor's decode, or standing surfaces copied
/// and encoded in pass order into the scratch byte
/// space and decoded under that descriptor, either
/// writing the attachment the CPU seed's bytes would
/// upload into. Judged only where the CPU seed itself
/// is exact - the same need, descriptor and overlay
/// coverage - so a miss here leaves the CPU seed
/// to answer whole, refusal included, and no shape
/// seeds on the GPU that the CPU would refuse.
/// Multisampled and raw64 targets keep the CPU seed:
/// their load spells per-sample or raw words no
/// fullscreen decode writes. The pipelines are probed
/// here, where the CPU seed can still answer.
#[cfg(test)]
pub(crate) fn gpu_seed(
    target: &RttTarget,
    live: &[LiveColour],
    support: ConvertSupport,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    decode_ready: &mut dyn FnMut(GuestDecodeSpec) -> bool,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
) -> Option<SeedPlan> {
    gpu_seed_judged(
        target,
        live,
        &mut SeedJudgement::new(target, live),
        support,
        convert_ready,
        decode_ready,
        encode_ready,
    )
}

/// The GPU seed answering from the pass start's
/// carried judgement: the need it judged, its exact
/// coverage spelled into the judgement's verdict and
/// the decode parts behind it answering from that
/// spelling.
pub(crate) fn gpu_seed_judged(
    target: &RttTarget,
    live: &[LiveColour],
    judgement: &mut SeedJudgement,
    support: ConvertSupport,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    decode_ready: &mut dyn FnMut(GuestDecodeSpec) -> bool,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
) -> Option<SeedPlan> {
    if judgement.need != SeedNeed::Required {
        return None;
    }
    let kind = ColourKind::of(target);
    if kind == ColourKind::Raw64 || scene_samples(target) != 1 || raw_msaa(target) {
        return None;
    }
    let descriptor = target_descriptor(target)?;
    let standing: Vec<usize> = live
        .iter()
        .enumerate()
        .filter(|(_, slot)| slot.standing)
        .map(|(index, _)| index)
        .collect();
    let surfaces: Vec<TargetSurface> = standing.iter().map(|&index| live[index].surface).collect();
    if !judgement.verdict.covers(&descriptor, &surfaces, &[]) {
        return None;
    }
    // Every surface the descriptor's tight rows touch
    // must rest on the GPU: a CPU-only surface's bytes
    // are the CPU seed's to compose, and a surface with
    // neither is its refusal to name.
    let touching: Vec<usize> = standing
        .iter()
        .copied()
        .filter(|&index| surface_tight_intersects_descriptor(&descriptor, &live[index].surface))
        .collect();
    if touching.is_empty() || touching.iter().any(|&index| live[index].gpu.is_none()) {
        return None;
    }
    // A float attachment seeds half texels whole, so
    // only a float descriptor spells it; a byte
    // attachment takes the quantised byte whatever
    // descriptor names it, wide lanes included, as
    // the CPU seed decodes them to the byte seam.
    let float_output = kind == ColourKind::Float16;
    if float_output
        && !matches!(
            descriptor.base_format,
            0x0b | 0x11 | 0x12 | 0x19 | 0x1a | 0x9a
        )
    {
        return None;
    }
    // A wide descriptor's sampled conversion and
    // decode pipelines write half texels whole, signed
    // and HDR lanes unclamped, so over a byte
    // attachment they would draw through a half-texel
    // pass into a byte framebuffer. The seed decode
    // writes byte texels instead, spelling the CPU
    // seed's byte decode lane for lane: the signed
    // lanes raw, by their integer form or by a scaled
    // lane whose value never ties, S5S5U6 by its
    // tabled bytes, and the float lanes clamped to
    // the byte with the CPU round whole. Every wide
    // spelling a target descriptor can name is one
    // of these, so none keeps the CPU seed for its
    // width alone.
    let wide_byte_seed = !float_output
        && matches!(
            descriptor.base_format,
            0x01 | 0x06 | 0x08 | 0x0a | 0x0d | 0x10 | 0x0b | 0x11 | 0x12 | 0x19 | 0x1a | 0x9a
        );
    if descriptor_is_wide(descriptor.base_format) && !float_output && !wide_byte_seed {
        return None;
    }
    // F16, F16F16 and F32 guest texels can spell a
    // NaN, whose sign and payload the CPU seed carries
    // into the half texel whole; a fragment store of
    // the same NaN canonicalises it, so the seed
    // decode writes the half bits through the
    // attachment's integer view instead, where the
    // device carries that spelling. The packed float
    // descriptors spell no NaN - every lane is a
    // finite small float - and seed through the float
    // decode as before. A device without the raw
    // spelling keeps the CPU seed whole.
    let raw_seed = float_output && matches!(descriptor.base_format, 0x0b | 0x11 | 0x12);
    if raw_seed && !support.raw_seed {
        return None;
    }
    // One touching surface converts whole where its
    // texel width spells the descriptor's: no scratch,
    // no copies, the encode and decode replayed per
    // texel exactly as the overlay paints them. A wide
    // byte seed and a raw float seed never convert:
    // the conversion pipeline writes the half texels a
    // sampled wide descriptor spells, canonicalising
    // a NaN on the way, so the decode composite below
    // spells even one touching surface.
    if !wide_byte_seed
        && !raw_seed
        && touching.len() == 1
        && support.shader
        && (!float_output || support.float_shader)
        && let Some(mut spec) = convert_spec(&descriptor, &live[touching[0]].surface)
    {
        let source = live[touching[0]].gpu.expect("checked above");
        if source.sampleable
            && !(source.kind == ColourKind::Srgb8 && source.present_view == vk::ImageView::null())
        {
            spec.float_output = float_output;
            if convert_ready(spec) {
                return Some(SeedPlan::Convert { spec, source });
            }
        }
    }
    // A composite copies and encodes into scratch in
    // pass order, latest writer last, and decodes
    // there; a writer neither spells keeps the CPU
    // seed whole.
    if !support.byte || !support.byte_decode {
        return None;
    }
    let mut spec = guest_decode_spec(&descriptor)?;
    spec.float_texels = float_output && !raw_seed;
    spec.byte_texels = wide_byte_seed;
    spec.raw_texels = raw_seed;
    let parts = guest_decode_parts_judged(&descriptor, &surfaces, &mut judgement.verdict)?;
    if !decode_range_fits(&descriptor, &parts, support) {
        return None;
    }
    let (parts, _, offset, texel_bytes) = parts;
    // A seed copy or encode names its surface's tight
    // extent whole: a stored grid wider than the
    // surface keeps the CPU seed, as before.
    if parts.iter().any(|part| {
        let slot = &live[standing[part.index]];
        let source = slot.gpu.expect("checked above");
        source.width != slot.surface.width || part.rows > source.height
    }) {
        return None;
    }
    let gpus: Vec<Option<ColourRef>> = standing.iter().map(|&index| live[index].gpu).collect();
    let copies = byte_copies(&parts, &gpus, support, encode_ready)?;
    decode_ready(spec).then_some(SeedPlan::Decode {
        copies,
        row_bytes: descriptor.row_bytes,
        offset,
        texel_bytes,
        spec,
    })
}
