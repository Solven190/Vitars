//! GPU-resident retained colour surfaces.
//!
//! A drawn pass copies its colour attachment into a retained
//! image in the same submission, as a depth store copies into
//! its retained surface. Composition, an exact sample and the
//! next frame's load then read that image on the GPU, so no
//! pass waits a fence to read its pixels back to the CPU and
//! no later pass uploads them again. CPU bytes exist only
//! where a consumer truly needs them: the final picture, a
//! small writeback, a raw64 window fill, or an inexact sample
//! reconstruction, each materialised on demand and cached in
//! the entry it came from.
//!
//! Retained images rest in transfer-source layout. A direct
//! sample transitions one to shader-readable for its pass and
//! back afterwards; every other reader copies out of it.
//! Destruction happens only where no submission can still
//! name the image: a waited fence, a drained chain, or the
//! renderer's drop after its idle. Replaced images recycle
//! into a small pool by shape, so a steady chain allocates
//! no retained image a frame either.

use super::*;

/// One retained colour image and the shape it was created
/// for, so a pooled image is only reused whole.
pub(super) struct ColourImage {
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
    /// View the present quad samples: the image's own, or a
    /// UNORM reinterpretation of an sRGB surface so its
    /// bytes present exactly as the CPU picture held them.
    /// Null when the kind cannot present directly.
    pub(super) present_view: vk::ImageView,
    /// Reinterpretation views a surface samples through:
    /// a raw64 surface's words as four halves and as two
    /// floats, an unorm surface as sRGB, and a float
    /// surface through an alpha-one view of its own
    /// texels and an integer view of its raw half bits.
    /// Null where the kind spells none.
    pub(super) sample_views: [vk::ImageView; 2],
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) kind: ColourKind,
    /// Created with sampled usage, so a later pass may bind
    /// it directly where the descriptor spells it exactly.
    pub(super) sampleable: bool,
    /// Written at least once: it rests in transfer-source
    /// layout, where a fresh image is still undefined.
    pub(super) initialized: bool,
}

impl ColourImage {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner waited the fence of the last
        // submission naming this image, drained the chain
        // that held it, or idled the device, and it was
        // created on this device.
        unsafe {
            if self.present_view != vk::ImageView::null() && self.present_view != self.view {
                device.destroy_image_view(self.present_view, None);
            }
            for sample_view in self.sample_views {
                if sample_view != vk::ImageView::null() && sample_view != self.view {
                    device.destroy_image_view(sample_view, None);
                }
            }
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }

    pub(super) fn reference(&self, guest_format: u32) -> ColourRef {
        ColourRef {
            image: self.image,
            view: self.view,
            present_view: self.present_view,
            sample_views: self.sample_views,
            width: self.width,
            height: self.height,
            kind: self.kind,
            guest_format,
            sampleable: self.sampleable,
        }
    }
}

/// A retained colour image named by handle: a composition
/// seed, a direct sample, or a CPU materialisation. The
/// owner - a live chain slot, the retained store, an
/// in-flight staged image, or the graveyard once retired -
/// outlives every submission that names it.
#[derive(Clone, Copy)]
pub(super) struct ColourRef {
    pub(super) image: vk::Image,
    pub(super) view: vk::ImageView,
    /// UNORM view of an sRGB surface, as on [`ColourImage`].
    pub(super) present_view: vk::ImageView,
    /// The raw64 reinterpretation views, as on
    /// [`ColourImage`].
    pub(super) sample_views: [vk::ImageView; 2],
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) kind: ColourKind,
    pub(super) guest_format: u32,
    pub(super) sampleable: bool,
}

impl ColourRef {
    /// Whether the view a direct bind of this image
    /// samples through exists: a float surface whose
    /// guest format stores no alpha binds its alpha-one
    /// view, and without it the exact fallback answers
    /// instead of a refusal at plan time.
    pub(super) fn direct_view_ready(&self) -> bool {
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
pub(super) fn alpha_not_stored(guest_format: u32) -> bool {
    matches!(guest_format & 0xff80_0000, 0x2100_0000 | 0x3100_0000)
}

/// Whether a GPU seed of `guest_format` held as `kind`
/// needs its alpha lane forced to one: only the float
/// attachment spells a lane the guest format never
/// stored; on a byte attachment the lane is a real byte
/// the seed carries whole.
pub(super) fn alpha_fix_needed(guest_format: u32, kind: ColourKind) -> bool {
    alpha_not_stored(guest_format) && kind == ColourKind::Float16
}

/// Force the alpha lane CPU bytes of an F11F11F10 surface
/// carry, as its readback always has.
pub(super) fn fix_alpha_not_stored(guest_format: u32, pixels: &mut [u8]) {
    if alpha_not_stored(guest_format) {
        for px in pixels.chunks_exact_mut(8) {
            px[6..8].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
    }
}

/// One live surface of a chain in progress: its identity,
/// whether it still stands as its address's colour, the GPU
/// image its pass retained (handle known at submission,
/// ownership arriving at its fence), and CPU bytes only
/// once a consumer materialised them.
pub(super) struct LiveColour {
    pub(super) surface: TargetSurface,
    pub(super) standing: bool,
    pub(super) gpu: Option<ColourRef>,
    pub(super) owned: Option<ColourImage>,
    pub(super) cpu: Option<Arc<[u8]>>,
    /// This pass rendered in place in an earlier live
    /// slot's image: that slot's ownership transfers here
    /// at commit and the earlier slot records nothing.
    pub(super) adopted_from: Option<usize>,
}

impl LiveColour {
    pub(super) fn new(surface: TargetSurface) -> Self {
        Self {
            surface,
            standing: true,
            gpu: None,
            owned: None,
            cpu: None,
            adopted_from: None,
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
pub(super) struct ColourConvertSpec {
    pub(super) surface_base: u32,
    pub(super) colour_selector: u32,
    pub(super) descriptor_base: u32,
    pub(super) descriptor_selector: u32,
    pub(super) float_source: bool,
    pub(super) src_offset: (u32, u32),
    /// Byte-space mapping where the descriptor's pitch
    /// differs from the surface's: `[descriptor row
    /// texels, surface stride texels, surface width,
    /// surface height]`, with `src_offset.0` the first
    /// texel's index in the surface's byte space. Zero
    /// is the plain translated window above.
    pub(super) byte_map: [u32; 4],
    /// Write half texels where a byte descriptor would
    /// quantise: a float attachment seeded from this
    /// conversion holds the descriptor's lanes whole,
    /// as its CPU seed bytes spell them. Only a seed
    /// into a float target sets it; a sampled conversion
    /// writes the seam its descriptor declares.
    pub(super) float_output: bool,
}

impl ColourConvertSpec {
    /// The spec as pipeline creation reads it: the
    /// window geometry pushes per conversion, so only
    /// whether the load is byte-mapped - its spelling
    /// differs - stands beside the format fields. Every
    /// offset and byte map of one conversion shares the
    /// one naga translation and driver compile instead
    /// of each paying its own toward the cache cap.
    pub(super) fn pipeline_spec(self) -> Self {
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
pub(super) struct GuestDecodeSpec {
    pub(super) base_format: u32,
    pub(super) selector: u32,
    /// Write half texels for a float attachment seeded
    /// from this decode, as [`ColourConvertSpec`] spells
    /// it; a sampled decode leaves it clear and writes
    /// the seam its descriptor declares.
    pub(super) float_texels: bool,
    /// Write byte texels for a byte attachment seeded
    /// from a wide descriptor, whose sampled decode
    /// writes half texels whole: the CPU seed decodes
    /// the wide lanes to the attachment's bytes, and
    /// this decode spells those bytes exact. Only
    /// that seed sets it.
    pub(super) byte_texels: bool,
    /// Write raw half texels through the integer view
    /// of a float attachment seeded from a NaN-capable
    /// descriptor: the CPU seed carries a NaN half's
    /// sign and payload whole, where a fragment store
    /// of the float lane canonicalises it, so the
    /// decode writes the half bits themselves. Only
    /// that seed sets it.
    pub(super) raw_texels: bool,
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
    pub(super) fn float_output(self) -> bool {
        !self.byte_texels
            && !self.raw_texels
            && (self.float_texels
                || super::descriptor_is_wide(self.base_format)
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
pub(super) struct GuestEncodeSpec {
    pub(super) surface_base: u32,
    pub(super) colour_selector: u32,
    pub(super) float_source: bool,
    pub(super) raw_halves: bool,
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
pub(super) struct ByteCopy {
    pub(super) source: ColourRef,
    pub(super) guest_bpp: u32,
    pub(super) pitch_px: u32,
    pub(super) rows: u32,
    pub(super) shift: u64,
    pub(super) encode: Option<GuestEncodeSpec>,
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
pub(super) enum ConvertBind {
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
pub(super) enum SampleBind {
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
pub(super) struct DirectBind {
    pub(super) draw: usize,
    pub(super) vertex: bool,
    pub(super) unit: u32,
    pub(super) bind: SampleBind,
}

/// The GPU samples one scene binds.
pub(super) type DirectBinds = Vec<DirectBind>;

/// Pooled retained images kept for reuse by shape, by
/// count and by bytes: a steady chain reuses a handful,
/// and a title rendering into ever-new large targets does
/// not pin the pool's whole history.
const COLOUR_POOL_CAP: usize = 12;
const COLOUR_POOL_BYTES: u64 = 32 << 20;

/// Return a replaced retained image to the pool for a later
/// pass of the same shape, or destroy it past the cap. The
/// caller proved nothing submitted still names it.
pub(super) fn recycle_colour(
    pool: &mut Vec<ColourImage>,
    device: &ash::Device,
    image: ColourImage,
) {
    let held: u64 = pool
        .iter()
        .map(|held| held.kind.readback_size(held.width, held.height))
        .sum();
    if pool.len() >= COLOUR_POOL_CAP
        || held + image.kind.readback_size(image.width, image.height) > COLOUR_POOL_BYTES
    {
        image.destroy(device);
    } else {
        pool.push(image);
    }
}

/// The destroy callback retained colour removals go
/// through, recycling by shape.
pub(super) fn colour_recycler<'a>(
    pool: &'a mut Vec<ColourImage>,
    device: ash::Device,
) -> impl FnMut(ColourImage) + 'a {
    move |image| recycle_colour(pool, &device, image)
}

/// Take a pooled retained image of exactly this shape, when
/// one is held.
pub(super) fn take_pooled_colour(
    pool: &mut Vec<ColourImage>,
    width: u32,
    height: u32,
    kind: ColourKind,
    sampleable: bool,
    raw_view: bool,
) -> Option<ColourImage> {
    // A surface encoding from its raw halves needs the
    // integer view its image was created with; a pooled
    // image without one would silently keep the CPU
    // overlay, so it never serves that surface.
    let index = pool.iter().position(|held| {
        held.width == width
            && held.height == height
            && held.kind == kind
            && held.sampleable == sampleable
            && (!raw_view || held.sample_views[1] != vk::ImageView::null())
    })?;
    Some(pool.swap_remove(index))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_scans_count_every_store_walk() {
        let mut retained = RetainedTargets::new();
        let key = TargetSurface {
            addr: 0x1000,
            width: 64,
            height: 64,
            stride_px: 64,
            format: 0,
            gamma: false,
        };
        retained.record(
            key,
            None,
            Some(Arc::from(vec![0u8; 64 * 64 * 4])),
            64 * 64 * 4,
            &mut |_| {},
        );
        assert_eq!(retained.scans, 0);
        assert_eq!(retained.sample_overlay_keys(0x1000, 16), vec![key]);
        let _ = retained.start(key, [0.0; 4], false);
        retained.invalidate_range(0x8000, 16, &mut |_| {});
        assert_eq!(retained.scans, 3);
        retained.begin_frame(&mut |_| {});
        assert!(retained.take_gpu(vk::Image::null()).is_none());
        let _ = retained.start(key, [0.0; 4], true);
        assert_eq!(retained.scans, 5);
        assert_eq!(retained.entries.len(), 1);
    }
}
