//! Scene planning: the planned textures one scene
//! uploads or converts, the sampler state each binds
//! through, the colour and depth sample plans a
//! retained surface answers, and the dedup indexes a
//! repeated spelling answers through. Recorded split
//! of `scene.rs` beside `scene_plan` (the
//! restructure's planned-types slice,
//! `docs/vulkan-restructure.md`, gate 3); the old
//! renderer calls everything here through its
//! imports, so what dedupes, what uploads and what a
//! sampler spells are exactly what they were before
//! the move.

use std::collections::HashMap;

use ash::vk;
use ash::vk::Handle as _;
use vitars_platform::gpu::Texels;

use super::scene_plan_surface::{
    ByteCopy, ColourConvertSpec, ColourRef, ConvertBind, DepthSampleSpec, DirectBinds,
    GuestDecodeSpec, SampleBind, SelfWindowSource,
};
use super::scene_plan_plane::PlanePatchGroup;
use super::texture_cache::TextureCacheKey;

/// One sampler state, exactly as created.
#[derive(PartialEq, Eq, Hash, Clone, Copy, Debug)]
pub(crate) struct SamplerKey {
    pub(crate) min_linear: bool,
    pub(crate) mag_linear: bool,
    pub(crate) mip_linear: bool,
    pub(crate) addr_u: u32,
    pub(crate) addr_v: u32,
    pub(crate) lod_min: u32,
    pub(crate) max_lod_bits: u32,
    /// Anisotropy level, 1 unless Settings raised it and
    /// minification filters linearly through the mips.
    pub(crate) anisotropy: u32,
}

/// The anisotropy ceiling a device offers: its limit
/// where the feature stands, floored at the single
/// sample every sampler may spell, and that floor
/// alone where the feature is absent whatever the
/// limit field carries.
pub(crate) fn anisotropy_ceiling(supported: bool, limit: f32) -> f32 {
    if supported { limit.max(1.0) } else { 1.0 }
}

/// The anisotropy cap one scene plans at: the
/// Settings ask clamped to the device ceiling, whole
/// samples only, so a ceiling between levels takes
/// the level below it and never a level the device
/// did not promise.
pub(crate) fn anisotropy_cap(settings: u32, ceiling: f32) -> u32 {
    (settings as f32).min(ceiling) as u32
}

/// The sampler for one bound texture, as a pure function of the
/// guest filter ask and what the planned format carries on this
/// device. Linear where the guest asked and the format filters
/// linearly; nearest otherwise, never a refusal, so a wide-float
/// surface samples on a device with no linear float filtering.
/// Anisotropy takes the Settings cap only where
/// minification survived linear through the mips: it is a
/// minification footprint technique, so a nearest
/// magnification leg never participates and does not
/// withhold it, while nearest minification or a disabled
/// mip filter is the guest's own ask and stays exact.
/// `lod_min` arrives already clamped to the chain (see
/// `effective_lod_min`); `levels` names the chain's last level.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sampler_key(
    min_filter_linear: bool,
    mag_filter_linear: bool,
    mip_filter: u32,
    linear_supported: bool,
    anisotropy_cap: u32,
    addr_u: u32,
    addr_v: u32,
    lod_min: u32,
    levels: u32,
) -> SamplerKey {
    let nearest = !linear_supported;
    let anisotropy_eligible = min_filter_linear && mip_filter != 0 && !nearest;
    SamplerKey {
        min_linear: min_filter_linear && !nearest,
        mag_linear: mag_filter_linear && !nearest,
        mip_linear: mip_filter != 0 && !nearest,
        addr_u,
        addr_v,
        lod_min,
        max_lod_bits: (levels.saturating_sub(1) as f32).to_bits(),
        anisotropy: if anisotropy_eligible {
            anisotropy_cap
        } else {
            1
        },
    }
}

/// One staging-to-image copy of a planned texture: one mip
/// level of one array layer, at its staging offset.
#[derive(Clone, Copy)]
pub(crate) struct PlannedCopy {
    pub(crate) offset: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) level: u32,
    pub(crate) layer: u32,
}

/// One texture image a scene uploads or converts, deduplicated
/// within the scene.
pub(crate) struct PlannedTexture {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) levels: u32,
    /// Array layers: six for a cube map, one otherwise.
    pub(crate) layers: u32,
    pub(crate) cube: bool,
    pub(crate) format: vk::Format,
    pub(crate) source_len: usize,
    /// The decode this image uploads, when it uploads one:
    /// a repeat bind of the same decode dedupes by identity,
    /// and its resident bytes verify a dedupe hit against
    /// the actual pixels instead of trusting the texture
    /// key alone, so no second copy of level 0 is kept.
    /// `None` for a conversion, whose dedupe names its
    /// spec and source image instead.
    pub(crate) source_id: Option<Texels>,
    pub(crate) copies: Vec<PlannedCopy>,
    /// The retained depth-stencil surface this image is converted
    /// from before the pass, when the binding samples one.
    pub(crate) depth_sample: Option<DepthSamplePlan>,
    /// The retained colour surface this image is converted
    /// from before the pass, when the binding samples one
    /// under a spelling no view binds directly.
    pub(crate) colour_sample: Option<ColourSamplePlan>,
    /// The retained-image cache entry this texture uploads
    /// into, or `None` for a depth conversion and the dummy
    /// texel, which are never retained.
    pub(crate) cache_key: Option<TextureCacheKey>,
    /// The retained image and view a cache hit samples
    /// instead of uploading: `copies` is then empty, and
    /// the image rests in shader-read-only layout.
    pub(crate) cached: Option<(vk::Image, vk::ImageView)>,
    /// A retained colour image bound directly: `cached`
    /// names it, it rests in transfer-source layout rather
    /// than shader-readable, and the pass returns it there.
    pub(crate) direct: bool,
    /// The format's linear-filtering proof already ran for
    /// this planned texture: a repeat binding dedupes
    /// before the device proofs, and only a linear binding
    /// against an unproven entry re-runs that one check.
    pub(crate) linear_proven: bool,
    /// Image bytes the retained cache accounts, the whole
    /// mip chain included however it was produced.
    pub(crate) upload_bytes: u64,
    /// The mip chain is generated on the GPU by blitting
    /// each level down from the one above, so staging
    /// carries level 0 alone. False where the device
    /// cannot blit the format linearly: the chain is then
    /// built on the CPU into staging whole, as before.
    pub(crate) generate_mips: bool,
}

/// One self window's dedup identity: its extent and
/// sample format, the conversion spec and gamma, and
/// which attachment contents it converts.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SelfWindowDedupKey {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: i32,
    pub(crate) spec: ColourConvertSpec,
    pub(crate) gamma: bool,
    pub(crate) source: SelfWindowSource,
}

/// One direct bind's place: the draw, stage and unit
/// it answers.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DirectBindKey {
    pub(crate) draw: usize,
    pub(crate) vertex: bool,
    pub(crate) unit: u32,
}

/// One depth plane conversion's dedup identity: its
/// format and extent, the sample spec, and the source
/// image, its sample count and the expansion.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DepthDedupKey {
    pub(crate) format: i32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) spec: DepthSampleSpec,
    pub(crate) image: u64,
    pub(crate) source_samples: u32,
    pub(crate) expand: bool,
}

/// One direct retained bind's dedup identity: the
/// sample format, image and view it binds.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DirectDedupKey {
    pub(crate) format: i32,
    pub(crate) image: u64,
    pub(crate) view: u64,
}

/// First-match hash indexes over one scene's planned
/// textures, one a dedup class. Each replaces a linear
/// `position` scan over every texture planned so far -
/// quadratic in a scene's distinct textures - and answers
/// the same first planned index the scan did: a class
/// inserts only on a miss, so the held index is the first
/// spelling planned, and a hit clones nothing.
#[derive(Default)]
pub(crate) struct TextureDedup {
    /// Uploaded and retained-cache textures, by the
    /// retained cache's own key: content identity plus
    /// every property that changes the image.
    /// Fx-hashed, as the retained index it probes
    /// beside is: an ordinary bound texture probes it
    /// once, under a six-integer key.
    pub(crate) identity: vitars_platform::fasthash::FxHashMap<TextureCacheKey, usize>,
    /// Direct retained binds, by sample format, image, view.
    pub(crate) direct: HashMap<DirectDedupKey, usize>,
    /// Retained conversions, bucketed by a hash of exactly
    /// the fields the dedup compares; the bucket keeps
    /// insertion order and the exact compare still decides,
    /// so a hash collision costs a compare, never a wrong
    /// texture.
    pub(crate) convert: HashMap<u64, Vec<usize>>,
    /// Self windows, by extent, format, spec, gamma, source.
    pub(crate) self_window: HashMap<SelfWindowDedupKey, usize>,
    /// Depth plane conversions, by format, extent, spec,
    /// source image, source samples and expansion.
    pub(crate) depth: HashMap<DepthDedupKey, usize>,
}

impl TextureDedup {
    /// Empty every index for the next scene, keeping the
    /// map allocations. Convert buckets drop with their
    /// keys: keeping cleared buckets would grow the map
    /// by every hash any scene ever named.
    pub(crate) fn clear(&mut self) {
        // Destructured whole: a sixth index must fail to
        // compile here until it clears too, never stale.
        let Self {
            identity,
            direct,
            convert,
            self_window,
            depth,
        } = self;
        identity.clear();
        direct.clear();
        convert.clear();
        self_window.clear();
        depth.clear();
    }
}

/// The direct binds of one scene indexed by the draw,
/// stage and unit they answer, first bind winning - the
/// same answer the per-sampler linear find gave, without
/// rescanning every bind for every sampler of every draw,
/// and without cloning the bind for a dedup hit.
/// Fx-hashed, as the SA-bank map is: the key is three
/// integers probed once a bound texture.
pub(crate) fn direct_bind_index(
    direct: &DirectBinds,
) -> vitars_platform::fasthash::FxHashMap<DirectBindKey, &SampleBind> {
    let mut index = vitars_platform::fasthash::FxHashMap::with_capacity_and_hasher(
        direct.len(),
        Default::default(),
    );
    for held in direct {
        index
            .entry(DirectBindKey {
                draw: held.draw,
                vertex: held.vertex,
                unit: held.unit,
            })
            .or_insert(&held.bind);
    }
    index
}

/// A hash of exactly the fields the conversion dedup
/// compares: extent, levels and sample format, then the
/// shader spelling's spec, source image and gamma, or
/// the byte spelling's row shape and copies.
pub(crate) fn convert_dedup_hash(
    width: u32,
    height: u32,
    levels: u32,
    gamma: bool,
    cube: bool,
    sample_format: vk::Format,
    convert: &ConvertBind,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (width, height, levels, cube, sample_format.as_raw()).hash(&mut hasher);
    match convert {
        ConvertBind::Shader { spec, source } => {
            0u8.hash(&mut hasher);
            spec.hash(&mut hasher);
            source.image.as_raw().hash(&mut hasher);
            gamma.hash(&mut hasher);
        }
        ConvertBind::Byte {
            copies,
            row_bytes,
            components,
            offset,
            texel_bytes,
            patch,
            decode,
            ..
        } => {
            1u8.hash(&mut hasher);
            (row_bytes, components, offset, texel_bytes, copies.len()).hash(&mut hasher);
            decode.hash(&mut hasher);
            for copy in copies {
                (
                    copy.source.image.as_raw(),
                    copy.guest_bpp,
                    copy.pitch_px,
                    copy.rows,
                    copy.shift,
                    copy.encode,
                )
                    .hash(&mut hasher);
            }
            patch.len().hash(&mut hasher);
            for group in patch {
                (
                    group.writer,
                    group.stencil,
                    group.source.image.as_raw(),
                    group.bytes.len(),
                )
                    .hash(&mut hasher);
                for byte in &group.bytes {
                    (byte.dst, byte.x, byte.y, byte.lane).hash(&mut hasher);
                }
            }
        }
    }
    hasher.finish()
}

/// One depth conversion planned whole: the guest texel shape,
/// the retained surface it reads (resting in transfer-source
/// layout, as a load source does) and the cached conversion
/// pipeline that writes it.
pub(crate) struct DepthSamplePlan {
    pub(crate) spec: DepthSampleSpec,
    pub(crate) source: vk::Image,
    pub(crate) source_format: vk::Format,
    pub(crate) convert: usize,
}

/// One colour conversion planned whole: a surface through
/// its conversion pipeline, or a byte view through copies
/// via the scratch buffer, from retained images resting in
/// transfer-source layout.
pub(crate) enum ColourSamplePlan {
    Shader {
        spec: ColourConvertSpec,
        source: ColourRef,
        gamma: bool,
        convert: usize,
    },
    /// A window of this scene's own colour target,
    /// converted out of the attachment: before the pass
    /// from its found contents, or in a cut before each
    /// reader from the live attachment.
    SelfWindow {
        spec: ColourConvertSpec,
        gamma: bool,
        convert: usize,
        source: SelfWindowSource,
    },
    Byte {
        copies: Vec<ByteCopy>,
        row_bytes: u32,
        components: u32,
        offset: u64,
        texel_bytes: u32,
        /// Plane patches over the copies, planned whole:
        /// each group's entries placed in the arena and
        /// its pipeline resolved, empty where the colour
        /// overlay alone spells the descriptor.
        patch: Vec<PlannedPlanePatch>,
        /// A guest decode pass over the scratch in
        /// place of the upload, planned whole: its
        /// spelling and cached pipeline.
        decode: Option<PlannedGuestDecode>,
        /// The encode pipeline each copy dispatches
        /// through, aligned with `copies`: `None` where
        /// the copy lands whole, the cached pipeline
        /// where its guest bytes encode into the
        /// scratch instead.
        encodes: Vec<Option<usize>>,
    },
}

/// One guest decode planned whole: the descriptor
/// spelling and the cached pipeline that decodes it.
#[derive(Clone, Copy)]
pub(crate) struct PlannedGuestDecode {
    pub(crate) spec: GuestDecodeSpec,
    pub(crate) pipeline: usize,
}

/// One plane patch planned whole: the group to write,
/// its cached pipeline, and where its entries - one
/// `vec4<u32>` a guest byte, scratch offset and sample
/// column, row and lane - sit in the scene arena.
pub(crate) struct PlannedPlanePatch {
    pub(crate) group: PlanePatchGroup,
    pub(crate) pipeline: usize,
    pub(crate) entries_offset: u64,
    pub(crate) entries_bytes: u64,
}

/// A scratch byte count rounded up to whole words:
/// the fill that zeroes the scratch is a
/// `vkCmdFillBuffer`, whose size must be a multiple
/// of four, and the buffer the pool sizes from the
/// same count must hold the rounded fill whole.
pub(crate) fn scratch_fill_bytes(bytes: u64) -> u64 {
    bytes.div_ceil(4).saturating_mul(4)
}

/// Whether two scratch parts must paint in pass order:
/// their byte spans overlap, or merely share a word.
/// An encode part writes its bytes by atomic
/// read-modify-write of the whole word they sit in, so
/// a copy landing in the same word's other bytes races
/// it even where the spans themselves are disjoint;
/// ordering only true overlaps would let the copy and
/// the encode's word land in either order and lose
/// bytes. Parts in disjoint words commute.
pub(crate) fn scratch_spans_race(a: (u64, u64), b: (u64, u64)) -> bool {
    let word = |span: (u64, u64)| (span.0 & !3, scratch_fill_bytes(span.1));
    let (a, b) = (word(a), word(b));
    a.0 < b.1 && b.0 < a.1
}

impl ColourSamplePlan {
    /// Scratch bytes the byte-view copies stage through, or
    /// zero for a shader conversion: the descriptor's byte
    /// space, or a copy's whole pitched rows where those
    /// run past it by their last row's padding, rounded
    /// up to whole words for the fill that zeroes it.
    pub(crate) fn scratch_bytes(&self, width: u32, height: u32) -> u64 {
        match self {
            Self::Shader { .. } | Self::SelfWindow { .. } => 0,
            Self::Byte {
                copies,
                row_bytes,
                offset,
                texel_bytes,
                decode,
                ..
            } => {
                // A decode reads whole words at the
                // descriptor's last byte: pad its space
                // to the word it names.
                let descriptor = *offset
                    + u64::from(height.saturating_sub(1)) * u64::from(*row_bytes)
                    + u64::from(width) * u64::from(*texel_bytes)
                    + if decode.is_some() { 3 } else { 0 };
                scratch_fill_bytes(
                    copies
                        .iter()
                        .map(|copy| {
                            copy.shift
                                + u64::from(copy.rows)
                                    * u64::from(copy.pitch_px)
                                    * u64::from(copy.guest_bpp)
                        })
                        .max()
                        .unwrap_or(0)
                        .max(descriptor),
                )
            }
        }
    }

    /// Whether the byte-view copies write every byte the
    /// descriptor upload reads: its tight rows only, at
    /// `offset` and `row_bytes` pitch. Where they do, the
    /// scratch buffer needs no zeroing first - padding
    /// between tight rows is never read, and every read
    /// byte is a copy's write whatever the buffer held.
    /// A shape this cannot prove covered answers false
    /// and keeps the zeroing, so the check may refuse a
    /// covered shape but never claim an uncovered one.
    pub(crate) fn byte_rows_covered(&self, width: u32, height: u32) -> bool {
        let Self::Byte {
            copies,
            row_bytes,
            offset,
            texel_bytes,
            ..
        } = self
        else {
            return false;
        };
        let tight = u128::from(width) * u128::from(*texel_bytes);
        if tight == 0 || height == 0 {
            return true;
        }
        // Walking interval ends across copy rows: bounded,
        // so a pathological shape falls back to zeroing
        // instead of spending recording time proving it.
        let mut steps = 0u32;
        for row in 0..height {
            let start = u128::from(*offset) + u128::from(row) * u128::from(*row_bytes);
            let end = start + tight;
            let mut at = start;
            while at < end {
                steps += 1;
                if steps > 8192 {
                    return false;
                }
                let mut reach = at;
                for copy in copies {
                    let pitch = u128::from(copy.pitch_px) * u128::from(copy.guest_bpp);
                    let copy_tight = u128::from(copy.source.width) * u128::from(copy.guest_bpp);
                    if pitch == 0 || copy_tight == 0 || at < u128::from(copy.shift) {
                        continue;
                    }
                    let copy_row = (at - u128::from(copy.shift)) / pitch;
                    if copy_row >= u128::from(copy.rows) {
                        continue;
                    }
                    let row_start = u128::from(copy.shift) + copy_row * pitch;
                    if at < row_start + copy_tight {
                        reach = reach.max(row_start + copy_tight);
                    }
                }
                if reach == at {
                    return false;
                }
                at = reach;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anisotropy_takes_the_settings_ask_only_to_the_device_ceiling() {
        // The ceiling: the limit where supported,
        // floored at one, and one alone unsupported.
        assert_eq!(anisotropy_ceiling(true, 16.0), 16.0);
        assert_eq!(anisotropy_ceiling(true, 0.5), 1.0);
        assert_eq!(anisotropy_ceiling(false, 16.0), 1.0);
        // The cap: the ask under the ceiling stands,
        // past it the ceiling decides, and a ceiling
        // between levels truncates to the level below.
        for (settings, ceiling, want) in [
            (1, 16.0, 1),
            (2, 16.0, 2),
            (16, 16.0, 16),
            (16, 8.0, 8),
            (16, 1.0, 1),
            (4, 2.5, 2),
            (2, 1.5, 1),
        ] {
            assert_eq!(
                anisotropy_cap(settings, ceiling),
                want,
                "settings {settings} ceiling {ceiling}"
            );
        }
    }
}

#[cfg(test)]
mod dedup_index_tests {
    use super::*;
    use crate::vulkan::scene_plan_spares::PlanSpares;
    use crate::vulkan::scene_plan_surface::DirectBind;
    use crate::vulkan::texture_cache::TextureCache;

    fn byte_bind(row_bytes: u32) -> SampleBind {
        SampleBind::Convert(ConvertBind::Byte {
            copies: Vec::new(),
            row_bytes,
            components: 0,
            offset: 0,
            texel_bytes: 4,
            patch: Vec::new(),
            format: vk::Format::R8G8B8A8_UNORM,
            decode: None,
        })
    }

    /// The direct-bind index answers the first bind for a
    /// draw, stage and unit, as the linear find did, and
    /// nothing for a unit no bind names.
    #[test]
    fn direct_bind_index_keeps_the_first_bind() {
        let direct: DirectBinds = vec![
            DirectBind {
                draw: 3,
                vertex: false,
                unit: 1,
                bind: byte_bind(16),
            },
            DirectBind {
                draw: 3,
                vertex: false,
                unit: 1,
                bind: byte_bind(32),
            },
            DirectBind {
                draw: 3,
                vertex: true,
                unit: 1,
                bind: byte_bind(64),
            },
        ];
        let index = direct_bind_index(&direct);
        let row = |key| match index.get(&key) {
            Some(SampleBind::Convert(ConvertBind::Byte { row_bytes, .. })) => Some(*row_bytes),
            _ => None,
        };
        let key = |draw, vertex, unit| DirectBindKey { draw, vertex, unit };
        assert_eq!(row(key(3, false, 1)), Some(16), "first bind wins");
        assert_eq!(row(key(3, true, 1)), Some(64), "stage is part of the key");
        assert_eq!(row(key(3, false, 2)), None, "unbound unit");
        assert_eq!(row(key(4, false, 1)), None, "unbound draw");
    }

    /// The SA-bank dedup map and the direct-bind index
    /// hash with Fx, never SipHash: a chain probes the SA
    /// map once a stage bank (592 probes in the measured
    /// shape, every allocation distinct) and the index
    /// once a bound texture (144) beside one entry a bind
    /// it holds, and both keys are plain integers - an
    /// allocation identity and extent, a draw, stage and
    /// unit - the shape the platform Fx hasher exists for.
    #[test]
    fn sa_and_direct_bind_maps_hash_with_fx() {
        use std::any::TypeId;
        fn type_id_of<T: 'static>(_: &T) -> TypeId {
            TypeId::of::<T>()
        }
        let fx = TypeId::of::<std::hash::BuildHasherDefault<vitars_platform::fasthash::FxHasher>>();
        assert_eq!(
            type_id_of(direct_bind_index(&DirectBinds::new()).hasher()),
            fx,
            "direct-bind index hasher"
        );
        assert_eq!(
            type_id_of(PlanSpares::default().sa_banks.hasher()),
            fx,
            "SA-bank dedup map hasher"
        );
    }

    /// The identity dedup index and the retained
    /// cache's index hash with Fx, never SipHash: an
    /// ordinary bound texture probes the dedup index
    /// once (144 a chain in the measured shape), and a
    /// first spelling in its scene probes the retained
    /// index once and enters the dedup index once
    /// beside it - up to 432 probes a chain under one
    /// six-integer key, while the window-block map
    /// probes zero times in that shape and the other
    /// dedup classes answer other bindings entirely.
    #[test]
    fn texture_identity_indexes_hash_with_fx() {
        use std::any::TypeId;
        fn type_id_of<T: 'static>(_: &T) -> TypeId {
            TypeId::of::<T>()
        }
        let fx = TypeId::of::<std::hash::BuildHasherDefault<vitars_platform::fasthash::FxHasher>>();
        assert_eq!(
            type_id_of(TextureDedup::default().identity.hasher()),
            fx,
            "identity dedup index hasher"
        );
        assert_eq!(
            type_id_of(TextureCache::<()>::new(0).index.hasher()),
            fx,
            "retained cache index hasher"
        );
    }

    /// The conversion bucket hash names exactly the dedup
    /// fields: an identical spelling hashes alike, and
    /// extent or the byte row shape move it. Gamma is a
    /// shader-spelling field; the byte spelling's sample
    /// format already names it.
    #[test]
    fn convert_dedup_hash_names_the_compared_fields() {
        let bind = match byte_bind(16) {
            SampleBind::Convert(convert) => convert,
            _ => unreachable!(),
        };
        let format = vk::Format::R8G8B8A8_UNORM;
        let hash = convert_dedup_hash(64, 32, 1, false, false, format, &bind);
        assert_eq!(
            hash,
            convert_dedup_hash(64, 32, 1, false, false, format, &bind)
        );
        assert_ne!(
            hash,
            convert_dedup_hash(128, 32, 1, false, false, format, &bind)
        );
        assert_ne!(
            hash,
            convert_dedup_hash(64, 32, 3, false, false, format, &bind)
        );
        assert_ne!(
            hash,
            convert_dedup_hash(64, 32, 1, false, true, format, &bind)
        );
        let other = match byte_bind(32) {
            SampleBind::Convert(convert) => convert,
            _ => unreachable!(),
        };
        assert_ne!(
            hash,
            convert_dedup_hash(64, 32, 1, false, false, format, &other)
        );
    }
    /// A sampler spells linear only where the guest
    /// asked and the format filters, anisotropy only
    /// under linear minification through the mips,
    /// and the mip ceiling names the last level.
    #[test]
    fn sampler_key_arms() {
        let key = sampler_key(true, true, 1, true, 8, 1, 2, 0, 5);
        assert!(key.min_linear && key.mag_linear && key.mip_linear);
        assert_eq!(key.anisotropy, 8);
        assert_eq!(key.max_lod_bits, 4.0f32.to_bits());
        let nearest = sampler_key(true, true, 1, false, 8, 1, 2, 0, 5);
        assert!(!nearest.min_linear && !nearest.mag_linear && !nearest.mip_linear);
        assert_eq!(nearest.anisotropy, 1);
        let no_mip = sampler_key(true, false, 0, true, 8, 0, 0, 0, 1);
        assert!(no_mip.min_linear && !no_mip.mag_linear && !no_mip.mip_linear);
        assert_eq!(no_mip.anisotropy, 1);
        assert_eq!(scratch_fill_bytes(5), 8);
        assert!(scratch_spans_race((0, 2), (2, 4)));
        assert!(!scratch_spans_race((0, 4), (4, 8)));
    }

}
