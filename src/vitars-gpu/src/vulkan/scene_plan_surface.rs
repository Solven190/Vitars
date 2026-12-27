//! Scene planning: the surface spellings a planned
//! scene names - a retained colour image by handle,
//! the conversion, decode and encode specs a sampled
//! surface spells, the binds an earlier surface
//! answers, the depth surface identity and plane
//! spec, and the plane writer a mixed descriptor
//! crosses. Recorded split of `scene.rs` beside
//! `scene_plan` (the restructure's planned-types
//! slice, `docs/vulkan-restructure.md`, gate 3); the
//! old renderer calls everything here through its
//! imports, so sampled-surface decisions, refusal
//! names and bind order are exactly what they were
//! before the move. Planning those cases - overlay,
//! mixed, self-window and dest-input - stays in the
//! old tree with the renderer state it drives.

use ash::vk;

use super::scene_plan_plane::PlanePatchGroup;

use super::translate::ColourKind;

/// A retained colour image named by handle: a composition
/// seed, a direct sample, or a CPU materialisation. The
/// owner - a live chain slot, the retained store, an
/// in-flight staged image, or the graveyard once retired -
/// outlives every submission that names it.
#[derive(Clone, Copy)]
pub(crate) struct ColourRef {
    pub(crate) image: vk::Image,
    pub(crate) view: vk::ImageView,
    /// UNORM view of an sRGB surface, as on `ColourImage`.
    pub(crate) present_view: vk::ImageView,
    /// The raw64 reinterpretation views, as on
    /// `ColourImage`.
    pub(crate) sample_views: [vk::ImageView; 2],
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) kind: ColourKind,
    pub(crate) guest_format: u32,
    pub(crate) sampleable: bool,
}

impl ColourRef {
    /// Whether the view a direct bind of this image
    /// samples through exists: a float surface whose
    /// guest format stores no alpha binds its alpha-one
    /// view, and without it the exact fallback answers
    /// instead of a refusal at plan time.
    pub(crate) fn direct_view_ready(&self) -> bool {
        self.sampleable
            && !(self.kind == ColourKind::Float16
                && alpha_not_stored(self.guest_format)
                && self.sample_views[0] == vk::ImageView::null())
    }
}

/// Whether a guest colour format is F11F11F10, whose
/// attachment alpha lane is not the surface's: CPU bytes
/// carry alpha one, and a composition seed from the GPU
/// image forces that lane on the GPU instead.
pub(crate) fn alpha_not_stored(guest_format: u32) -> bool {
    matches!(guest_format & 0xff80_0000, 0x2100_0000 | 0x3100_0000)
}

/// Whether a GPU seed of `guest_format` held as `kind`
/// needs its alpha lane forced to one: only the float
/// attachment spells a lane the guest format never
/// stored; on a byte attachment the lane is a real byte
/// the seed carries whole.
pub(crate) fn alpha_fix_needed(guest_format: u32, kind: ColourKind) -> bool {
    alpha_not_stored(guest_format) && kind == ColourKind::Float16
}

/// Force the alpha lane CPU bytes of an F11F11F10 surface
/// carry, as its readback always has.
pub(crate) fn fix_alpha_not_stored(guest_format: u32, pixels: &mut [u8]) {
    if alpha_not_stored(guest_format) {
        for px in pixels.chunks_exact_mut(8) {
            px[6..8].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
    }
}

/// One surface's conversion spelling: its masked colour
/// base and the colour selector its lanes were packed
/// under, the descriptor base format and selector they
/// are read back under, whether the retained image holds
/// halves or bytes, and where in the surface the
/// descriptor's first texel sits. Selectors are
/// normalised at construction to the values that change
/// the generated shader, so spellings the shader spells
/// identically share one cached pipeline; the window
/// geometry rides push constants, so windows at every
/// offset and byte-map spelling share the pipeline
/// their format fields spell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ColourConvertSpec {
    pub(crate) surface_base: u32,
    pub(crate) colour_selector: u32,
    pub(crate) descriptor_base: u32,
    pub(crate) descriptor_selector: u32,
    pub(crate) float_source: bool,
    pub(crate) src_offset: (u32, u32),
    /// Byte-space mapping where the descriptor's pitch
    /// differs from the surface's: `[descriptor row
    /// texels, surface stride texels, surface width,
    /// surface height]`, with `src_offset.0` the first
    /// texel's index in the surface's byte space. Zero
    /// is the plain translated window above.
    pub(crate) byte_map: [u32; 4],
    /// Write half texels where a byte descriptor would
    /// quantise: a float attachment seeded from this
    /// conversion holds the descriptor's lanes whole,
    /// as its CPU seed bytes spell them. Only a seed
    /// into a float target sets it; a sampled conversion
    /// writes the seam its descriptor declares.
    pub(crate) float_output: bool,
}

impl ColourConvertSpec {
    /// The spec as pipeline creation reads it: the
    /// window geometry pushes per conversion, so only
    /// whether the load is byte-mapped - its spelling
    /// differs - stands beside the format fields. Every
    /// offset and byte map of one conversion shares the
    /// one naga translation and driver compile instead
    /// of each paying its own toward the cache cap.
    pub(crate) fn pipeline_spec(self) -> Self {
        Self {
            src_offset: (0, 0),
            byte_map: if self.byte_map == [0; 4] {
                [0; 4]
            } else {
                [1; 4]
            },
            ..self
        }
    }
}

/// One descriptor spelling no image format spells
/// whole, decoded per texel from the guest byte space
/// the byte view's copies land in scratch: the base
/// format and its normalised selector, the two fields
/// that change the generated decode shader, so
/// spellings it spells identically share one cached
/// pipeline. The row shape rides push constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct GuestDecodeSpec {
    pub(crate) base_format: u32,
    pub(crate) selector: u32,
    /// Write half texels for a float attachment seeded
    /// from this decode, as [`ColourConvertSpec`] spells
    /// it; a sampled decode leaves it clear and writes
    /// the seam its descriptor declares.
    pub(crate) float_texels: bool,
    /// Write byte texels for a byte attachment seeded
    /// from a wide descriptor, whose sampled decode
    /// writes half texels whole: the CPU seed decodes
    /// the wide lanes to the attachment's bytes, and
    /// this decode spells those bytes exact. Only
    /// that seed sets it.
    pub(crate) byte_texels: bool,
    /// Write raw half texels through the integer view
    /// of a float attachment seeded from a NaN-capable
    /// descriptor: the CPU seed carries a NaN half's
    /// sign and payload whole, where a fragment store
    /// of the float lane canonicalises it, so the
    /// decode writes the half bits themselves. Only
    /// that seed sets it.
    pub(crate) raw_texels: bool,
}

impl GuestDecodeSpec {
    /// Whether the decode writes half texels: a wide
    /// descriptor's lanes whole, the four-half identity
    /// spelling, or a float seed's lanes whole. A wide
    /// byte seed writes byte texels and a NaN-capable
    /// float seed raw half texels instead, as every
    /// other spelling writes the byte
    /// image the CPU reconstruction uploads, gamma
    /// sampled through its sRGB view.
    pub(crate) fn float_output(self) -> bool {
        !self.byte_texels
            && !self.raw_texels
            && (self.float_texels
                || vitars_platform::gpu::wide_base_format(self.base_format)
                || self.base_format == 0x1b)
    }
}

/// One surface's guest encode spelling: its masked
/// colour base and normalised colour selector, and
/// whether the retained image holds halves or bytes.
/// A NaN-capable float surface encodes from its raw
/// half bits through the integer view instead of a
/// float load, so a NaN's sign and payload land as
/// the CPU encode copies them. The fields that change
/// the generated encode shader, so spellings it spells
/// identically share one cached pipeline; the row
/// shape rides push constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct GuestEncodeSpec {
    pub(crate) surface_base: u32,
    pub(crate) colour_selector: u32,
    pub(crate) float_source: bool,
    pub(crate) raw_halves: bool,
}

/// One surface's tight rows landing in a byte-view
/// scratch byte space, in pass order over the surfaces
/// around it: the retained image, its guest bytes a
/// pixel, its guest pitch in pixels, how many of its
/// rows the descriptor's byte space can touch, and
/// where its first row lands in the scratch. An
/// identity-encoded surface copies there whole; a
/// packed, permuted or packed-float surface encodes
/// there through its guest encode spelling instead,
/// where the CPU overlay materialised it behind a
/// fence and encoded its rows on the CPU.
#[derive(Clone, Copy)]
pub(crate) struct ByteCopy {
    pub(crate) source: ColourRef,
    pub(crate) guest_bpp: u32,
    pub(crate) pitch_px: u32,
    pub(crate) rows: u32,
    pub(crate) shift: u64,
    pub(crate) encode: Option<GuestEncodeSpec>,
}

/// A sample served by converting retained GPU images in
/// the consuming scene's own command buffer, queued behind
/// their writers: one surface through the conversion
/// shader that replays its guest encode and the
/// descriptor's decode, or a byte view of the surfaces
/// under it through copies and guest encodes via a
/// scratch buffer, sampled through the descriptor
/// routing's lane
/// permutation. Neither waits a fence nor crosses to the
/// CPU, where the overlay reconstruction did both.
#[derive(Clone)]
pub(crate) enum ConvertBind {
    Shader {
        spec: ColourConvertSpec,
        source: ColourRef,
    },
    Byte {
        copies: Vec<ByteCopy>,
        row_bytes: u32,
        /// Lane routing packed three bits a channel
        /// in Vulkan component-swizzle order, zero
        /// for the identity routing.
        components: u32,
        offset: u64,
        texel_bytes: u32,
        format: vk::Format,
        /// Plane guest bytes a mixed descriptor's tail
        /// reads, patched into the scratch on the GPU
        /// after the copies land; empty where the colour
        /// overlay alone spells the descriptor.
        patch: Vec<PlanePatchGroup>,
        /// A decode pass over the scratch instead of
        /// the buffer-to-image upload: the descriptor
        /// spelling no image format spells whole, its
        /// guest bytes decoded per texel exactly as
        /// the CPU reconstruction decodes them.
        /// `None` is the plain byte view, sampled
        /// through `components` routing.
        decode: Option<GuestDecodeSpec>,
    },
}

/// How one binding samples an earlier surface on the GPU:
/// the retained image bound whole where the descriptor
/// spells it exactly, or a conversion of it where it
/// spells another view the GPU can still produce exactly.
#[derive(Clone)]
pub(crate) enum SampleBind {
    Direct(ColourRef),
    Convert(ConvertBind),
    /// An earlier surface answers this binding on the
    /// CPU, or the own attachment wins over that answer:
    /// either way an earlier answer exists, which the
    /// self-window judgement reads where the substituted
    /// descriptor no longer spells the window geometry.
    Earlier,
}

/// One GPU sample one scene binds: the draw, stage
/// and sampler unit it answers, and the retained
/// image or conversion it names instead of an upload
/// of reconstructed bytes.
pub(crate) struct DirectBind {
    pub(crate) draw: usize,
    pub(crate) vertex: bool,
    pub(crate) unit: u32,
    pub(crate) bind: SampleBind,
}

/// The GPU samples one scene binds.
pub(crate) type DirectBinds = Vec<DirectBind>;

/// One retained depth-stencil surface's identity: guest depth
/// address, raster extent, the Vulkan depth format it was
/// stored in and its sample count. A load at another extent,
/// format or count is another surface, not a reinterpretation
/// of this one: per-sample depth has no exact spelling at a
/// different count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DepthKey {
    pub(crate) addr: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: i32,
    pub(crate) samples: u32,
}

#[cfg(test)]
pub(crate) fn depth_key(addr: u32, width: u32, height: u32, format: vk::Format) -> DepthKey {
    depth_key_samples(addr, width, height, format, 1)
}

pub(crate) fn depth_key_samples(
    addr: u32,
    width: u32,
    height: u32,
    format: vk::Format,
    samples: u32,
) -> DepthKey {
    DepthKey {
        addr,
        width,
        height,
        format: format.as_raw(),
        samples,
    }
}

/// Estimated retained size of one depth-stencil surface, at the
/// widest format this renderer chooses: the cap accounting only,
/// never a guest layout claim.
pub(crate) fn depth_bytes(width: u32, height: u32, samples: u32) -> usize {
    (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(samples.max(1) as usize)
        .saturating_mul(8)
}

/// Whether a depth load renders in place: the load
/// and the store name the same retained surface, so
/// the attachment is that image and no entry copy is
/// recorded. A load with no store, a store with no
/// load, and two absent keys adopt nothing - the
/// absent pair is no surface at all. A wrong fact
/// here either copies a surface into itself or,
/// worse, renders into a retained image a later load
/// still names under another key.
pub(crate) fn depth_load_adopts(load: Option<DepthKey>, store: Option<DepthKey>) -> bool {
    load.is_some() && load == store
}

/// Which plane of a retained depth-stencil surface a texture
/// binding names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum DepthPlane {
    Depth,
    Stencil,
}

/// A guest texture descriptor that names a depth or stencil
/// plane exactly: the base format and swizzle selector the
/// conversion must reproduce. The formats are the ones a depth
/// surface is sampled through, as the CPU decode spells them:
/// `F32`/`F32M` (0x12/0x13, one float lane routed by SWIZZLE1),
/// `X8U24` (0x15, a stencil byte over a 24-bit depth,
/// routed by SWIZZLE2) and `U16` (0x09, a 16-bit unorm lane
/// routed by SWIZZLE1, the D16 surface's own spelling) for
/// the depth plane, and `U8` (0x00, SWIZZLE1) for a separate
/// stencil plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DepthSampleSpec {
    pub(crate) plane: DepthPlane,
    pub(crate) base_format: u32,
    pub(crate) selector: u32,
}

impl DepthSampleSpec {
    /// Whether the conversion reads the stencil aspect.
    pub(crate) fn needs_stencil(self) -> bool {
        self.plane == DepthPlane::Stencil || self.base_format == 0x15
    }

    /// Whether the conversion reads the depth aspect.
    pub(crate) fn needs_depth(self) -> bool {
        self.plane == DepthPlane::Depth
    }
}

/// Which attachment contents a self window converts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SelfWindowSource {
    /// As the pass found it, converted before the pass.
    Start,
    /// As the earlier draws left it, converted in a cut
    /// before each reader.
    Live,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The alpha lane is unstored exactly for the two
    /// F11F11F10 base spellings, the fix forces it
    /// only there, and only a float attachment needs
    /// the GPU fix.
    #[test]
    fn alpha_not_stored_arms() {
        assert!(alpha_not_stored(0x2100_0000));
        assert!(alpha_not_stored(0x3100_1234));
        assert!(!alpha_not_stored(0x1100_0000));
        assert!(alpha_fix_needed(0x2100_0000, ColourKind::Float16));
        assert!(!alpha_fix_needed(0x2100_0000, ColourKind::Unorm8));
        let mut pixels = [0u8; 16];
        fix_alpha_not_stored(0x2100_0000, &mut pixels);
        assert_eq!(&pixels[6..8], &0x3c00u16.to_le_bytes());
        assert_eq!(&pixels[14..16], &0x3c00u16.to_le_bytes());
        let mut pixels = [0u8; 8];
        fix_alpha_not_stored(0x1100_0000, &mut pixels);
        assert_eq!(pixels, [0u8; 8]);
    }

    /// A conversion's pipeline spelling drops the
    /// window geometry and keeps only whether the
    /// load is byte-mapped; a decode writes half
    /// texels exactly on its float arms.
    #[test]
    fn spec_pipeline_and_float_arms() {
        let spec = ColourConvertSpec {
            surface_base: 1,
            colour_selector: 2,
            descriptor_base: 3,
            descriptor_selector: 4,
            float_source: true,
            src_offset: (5, 6),
            byte_map: [7, 8, 9, 10],
            float_output: true,
        };
        let pipeline = spec.pipeline_spec();
        assert_eq!(pipeline.src_offset, (0, 0));
        assert_eq!(pipeline.byte_map, [1; 4]);
        assert_eq!(pipeline.surface_base, 1);
        let plain = ColourConvertSpec {
            byte_map: [0; 4],
            ..spec
        };
        assert_eq!(plain.pipeline_spec().byte_map, [0; 4]);
        let decode = GuestDecodeSpec {
            base_format: 0x1b,
            selector: 0,
            float_texels: false,
            byte_texels: false,
            raw_texels: false,
        };
        assert!(decode.float_output());
        assert!(!GuestDecodeSpec {
            byte_texels: true,
            ..decode
        }
        .float_output());
        assert!(!GuestDecodeSpec {
            base_format: 0,
            ..decode
        }
        .float_output());
    }

    /// Depth identity carries address, extent, format
    /// and count whole, and adoption needs the same
    /// held surface on both sides.
    #[test]
    fn depth_key_and_adoption_arms() {
        let key = depth_key_samples(0x1000, 960, 544, vk::Format::D24_UNORM_S8_UINT, 2);
        assert_eq!(key.addr, 0x1000);
        assert_eq!(key.samples, 2);
        assert_ne!(
            key,
            depth_key_samples(0x1000, 960, 544, vk::Format::D24_UNORM_S8_UINT, 1)
        );
        assert!(depth_load_adopts(Some(key), Some(key)));
        assert!(!depth_load_adopts(None, None));
        assert!(!depth_load_adopts(Some(key), None));
        assert_eq!(depth_bytes(4, 2, 0), 64);
    }
}
