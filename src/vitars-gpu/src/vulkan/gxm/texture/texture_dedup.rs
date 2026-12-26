//! First-match dedup indexes over one scene's planned
//! textures and direct binds, so planning a repeated
//! texture or bind answers the first spelling planned
//! instead of rescanning every texture planned so far.

use super::super::depth_plan::DepthDedupKey;
use super::super::direct_plan::DirectDedupKey;
use super::super::*;

use ash::vk::Handle as _;
use vitars_platform::fasthash::{FxHashMap, FxHasher};

/// First-match hash indexes over one scene's planned
/// textures, one a dedup class. Each replaces a linear
/// `position` scan over every texture planned so far -
/// quadratic in a scene's distinct textures - and answers
/// the same first planned index the scan did: a class
/// inserts only on a miss, so the held index is the first
/// spelling planned, and a hit clones nothing.
#[derive(Default)]
pub(in super::super) struct TextureDedup {
    /// Uploaded and retained-cache textures, by the
    /// retained cache's own key: content identity plus
    /// every property that changes the image.
    /// Fx-hashed, as the retained index it probes
    /// beside is: an ordinary bound texture probes it
    /// once, under a six-integer key.
    pub(in super::super) identity: FxHashMap<TextureCacheKey, usize>,
    /// Direct retained binds, by sample format, image, view.
    pub(in super::super) direct: FxHashMap<DirectDedupKey, usize>,
    /// Retained conversions, bucketed by a hash of exactly
    /// the fields the dedup compares; the bucket keeps
    /// insertion order and the exact compare still decides,
    /// so a hash collision costs a compare, never a wrong
    /// texture.
    pub(in super::super) convert: FxHashMap<u64, Vec<usize>>,
    /// Self windows, by extent, format, spec, gamma, source.
    pub(in super::super) self_window: FxHashMap<SelfWindowDedupKey, usize>,
    /// Depth plane conversions, by format, extent, spec,
    /// source image, source samples and expansion.
    pub(in super::super) depth: FxHashMap<DepthDedupKey, usize>,
}

impl TextureDedup {
    /// Empty every index for the next scene, keeping the
    /// map allocations. Convert buckets drop with their
    /// keys: keeping cleared buckets would grow the map
    /// by every hash any scene ever named.
    pub(in super::super) fn clear(&mut self) {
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
pub(in super::super) fn direct_bind_index(
    direct: &DirectBinds,
) -> FxHashMap<DirectBindKey, &SampleBind> {
    let mut index = FxHashMap::with_capacity_and_hasher(direct.len(), Default::default());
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
pub(in super::super) fn convert_dedup_hash(
    width: u32,
    height: u32,
    levels: u32,
    gamma: bool,
    cube: bool,
    sample_format: vk::Format,
    convert: &ConvertBind,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = FxHasher::default();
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

#[cfg(test)]
mod dedup_index_tests {
    use super::*;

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
        let fx = TypeId::of::<
            std::hash::BuildHasherDefault<vitars_platform::fasthash::FxHasher>,
        >();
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
        let fx = TypeId::of::<
            std::hash::BuildHasherDefault<vitars_platform::fasthash::FxHasher>,
        >();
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
        assert_eq!(hash, convert_dedup_hash(64, 32, 1, false, false, format, &bind));
        assert_ne!(hash, convert_dedup_hash(128, 32, 1, false, false, format, &bind));
        assert_ne!(hash, convert_dedup_hash(64, 32, 3, false, false, format, &bind));
        assert_ne!(hash, convert_dedup_hash(64, 32, 1, false, true, format, &bind));
        let other = match byte_bind(32) {
            SampleBind::Convert(convert) => convert,
            _ => unreachable!(),
        };
        assert_ne!(hash, convert_dedup_hash(64, 32, 1, false, false, format, &other));
    }
}
