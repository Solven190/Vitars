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
/// identically share one cached pipeline; the source
/// offset is baked into the shader's load, so windows at
/// different offsets are different pipelines and only a
/// window at the same offset shares one.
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
                || super::target_sample::descriptor_is_wide(self.base_format)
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

/// Which GPU conversions this device can carry, judged
/// once for the renderer's life from its format answers:
/// a conversion the device cannot carry keeps the CPU
/// reconstruction, never a refusal the reconstruction
/// would not have made.
#[derive(Clone, Copy, Default)]
pub(super) struct ConvertSupport {
    pub(super) shader: bool,
    /// The half-texel image a float descriptor's
    /// conversion writes can attach and filter linearly;
    /// without it that spelling keeps the CPU
    /// reconstruction, which now preserves the lanes too.
    pub(super) float_shader: bool,
    pub(super) byte: bool,
    /// The one- and two-lane byte images (R8/RG8 in
    /// UNORM and SNORM) can sample, filter linearly
    /// and take transfers; judged apart from `byte`
    /// so a device missing one keeps the four-lane
    /// byte view whole.
    pub(super) byte_lane: bool,
    /// The signed 16-bit lane images (R16/RG16/RGBA16
    /// SNORM) can sample, filter linearly and take
    /// transfers; judged apart from `byte_lane` and
    /// from the float lanes, so a device missing one
    /// family keeps the rest whole.
    pub(super) byte_word_snorm: bool,
    /// The float 16-bit lane images (R16/RG16/RGBA16
    /// SFLOAT) likewise.
    pub(super) byte_word_float: bool,
    /// The single-float word image (R32 SFLOAT) can
    /// sample, filter linearly and take transfers
    /// both ways - the cube replication copies layer
    /// 0 over the rest; linear filtering of 32-bit
    /// float is no device's debt, so it is judged
    /// apart from the word lanes, and a device
    /// missing it keeps the F32 reconstruction and
    /// the rest whole.
    pub(super) byte_float32: bool,
    /// The guest decode pass can attach and sample
    /// its byte and half images, sample the gamma
    /// sRGB view, and bind the scratch as a fragment
    /// storage buffer; judged apart from `byte`, so
    /// a device missing it keeps the reconstruction
    /// for the spellings no image format spells.
    pub(super) byte_decode: bool,
    /// The storage range one decode binding may name:
    /// a descriptor byte space past it keeps the CPU
    /// reconstruction whole.
    pub(super) byte_decode_range: u64,
    /// A non-identity writer in a composite encodes
    /// its guest bytes into the scratch in a compute
    /// dispatch: the byte and half source images can
    /// sample, and a compute stage can bind the
    /// scratch as storage under the encode's push
    /// constants. Judged apart from `byte`, so a
    /// device missing it keeps the CPU overlay for
    /// composites alone and the identity byte view
    /// whole.
    pub(super) byte_encode: bool,
    /// A NaN-capable float writer encodes from its raw
    /// half bits: the integer view of the half image
    /// can sample, and the half image can be created
    /// mutable-format under every usage its creation
    /// may carry, input attachment included. Judged
    /// apart from `byte_encode`, so a device missing
    /// it keeps the CPU overlay for those writers
    /// alone and every other encode whole.
    pub(super) byte_encode_raw: bool,
    /// A NaN-capable float target seeds through the
    /// integer view of its half attachment: that view's
    /// format can attach, and the half image can be
    /// created mutable-format under every usage its
    /// creation may carry, input attachment included.
    /// Judged apart from `byte_encode_raw`, so a device
    /// missing it keeps the CPU seed for those targets
    /// alone and every other seed whole.
    pub(super) raw_seed: bool,
    /// The converted image's format can generate its
    /// mip chain by blitting each level down from the
    /// one below, judged per format a chain conversion
    /// may write: the byte image, its gamma sRGB form
    /// and the half image. A descriptor declaring a
    /// chain over a format the device cannot blit
    /// keeps the CPU reconstruction, whose upload
    /// builds the chain on the CPU instead.
    pub(super) mip_unorm: bool,
    pub(super) mip_srgb: bool,
    pub(super) mip_half: bool,
}

pub(super) fn convert_support(device: &Device) -> ConvertSupport {
    let features = |format| device.format_features(format);
    let sampled_linear = vk::FormatFeatureFlags::SAMPLED_IMAGE
        | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    let unorm = features(vk::Format::R8G8B8A8_UNORM);
    let srgb = features(vk::Format::R8G8B8A8_SRGB);
    ConvertSupport {
        float_shader: features(vk::Format::R16G16B16A16_SFLOAT)
            .contains(sampled_linear | vk::FormatFeatureFlags::COLOR_ATTACHMENT),
        shader: features(vk::Format::R16G16B16A16_SFLOAT)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            && unorm.contains(sampled_linear | vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            && srgb.contains(sampled_linear)
            && device
                .image_format_properties(
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    vk::ImageCreateFlags::MUTABLE_FORMAT,
                )
                .is_some(),
        byte: unorm.contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
            && srgb.contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
            && features(vk::Format::R8G8B8A8_SNORM)
                .contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
            && [
                vk::Format::R32G32_UINT,
                vk::Format::R8G8B8A8_UNORM,
                vk::Format::R8G8B8A8_SRGB,
            ]
            .iter()
            .all(|format| features(*format).contains(vk::FormatFeatureFlags::TRANSFER_SRC)),
        byte_lane: [
            vk::Format::R8_UNORM,
            vk::Format::R8_SNORM,
            vk::Format::R8G8_UNORM,
            vk::Format::R8G8_SNORM,
        ]
        .iter()
        .all(|format| {
            features(*format)
                .contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
        }),
        byte_word_snorm: [
            vk::Format::R16_SNORM,
            vk::Format::R16G16_SNORM,
            vk::Format::R16G16B16A16_SNORM,
        ]
        .iter()
        .all(|format| {
            features(*format)
                .contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
        }),
        byte_word_float: [
            vk::Format::R16_SFLOAT,
            vk::Format::R16G16_SFLOAT,
            vk::Format::R16G16B16A16_SFLOAT,
        ]
        .iter()
        .all(|format| {
            features(*format)
                .contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
        }),
        byte_float32: features(vk::Format::R32_SFLOAT).contains(
            sampled_linear
                | vk::FormatFeatureFlags::TRANSFER_DST
                | vk::FormatFeatureFlags::TRANSFER_SRC,
        ),
        byte_decode: unorm.contains(sampled_linear | vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            && srgb.contains(sampled_linear)
            && features(vk::Format::R16G16B16A16_SFLOAT)
                .contains(sampled_linear | vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            && device
                .image_format_properties(
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    vk::ImageCreateFlags::MUTABLE_FORMAT,
                )
                .is_some()
            && device.limits().max_per_stage_descriptor_storage_buffers >= 1
            && device.limits().max_push_constants_size >= 16,
        byte_decode_range: u64::from(device.limits().max_storage_buffer_range),
        byte_encode: unorm.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            && features(vk::Format::R16G16B16A16_SFLOAT)
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            && device.limits().max_per_stage_descriptor_storage_buffers >= 1
            && device.limits().max_push_constants_size >= 24,
        // The usage judged is the usage created: a
        // retained float image may also carry input
        // attachment for destination reads, so the
        // mutable-format spelling is asked with it -
        // a device that cannot carry the whole usage
        // keeps the CPU overlay whole, never a creation
        // the judgement did not cover.
        byte_encode_raw: features(vk::Format::R32G32_UINT)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            && device
                .image_format_properties(
                    vk::Format::R16G16B16A16_SFLOAT,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::INPUT_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageCreateFlags::MUTABLE_FORMAT,
                )
                .is_some(),
        // The seed attachment is created under the
        // same whole usage - retained or pooled, input
        // attachment included - so the mutable-format
        // spelling is asked with it, and the integer
        // view the raw decode writes through must
        // attach: a device that cannot carry either
        // keeps the CPU seed whole.
        raw_seed: features(vk::Format::R16G16B16A16_UINT)
            .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            && device
                .image_format_properties(
                    vk::Format::R16G16B16A16_SFLOAT,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::INPUT_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageCreateFlags::MUTABLE_FORMAT,
                )
                .is_some(),
        // Generation blits beside the conversion's own
        // usage, so the whole spelling is judged here:
        // a device that cannot carry it keeps the CPU
        // reconstruction, never a planner refusal the
        // upload would not have made.
        mip_unorm: mip_generation_supported(unorm)
            && device
                .image_format_properties(
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageCreateFlags::MUTABLE_FORMAT,
                )
                .is_some(),
        mip_srgb: mip_generation_supported(srgb)
            && device
                .image_format_properties(
                    vk::Format::R8G8B8A8_SRGB,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageCreateFlags::empty(),
                )
                .is_some(),
        mip_half: mip_generation_supported(features(vk::Format::R16G16B16A16_SFLOAT))
            && device
                .image_format_properties(
                    vk::Format::R16G16B16A16_SFLOAT,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageCreateFlags::empty(),
                )
                .is_some(),
    }
}

/// GPU samples one scene binds, by
/// `(draw index, vertex stage, sampler unit)`: the retained
/// image or conversion a binding names, instead of an
/// upload of reconstructed bytes.
pub(super) type DirectBinds = Vec<(usize, bool, u32, SampleBind)>;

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

/// Which passes of a chain read their colour back to the
/// CPU: the final picture, and the latest pass at each
/// address a small writeback could name - whole within the
/// texel cap, or a large target whose last painted region
/// is within it, which the caller's region rule may write
/// back in part. Every other pass stays on the GPU; an
/// over-inclusive region judgement here only costs a
/// readback the caller then declines.
pub(super) fn chain_readbacks(scenes: &[RenderScene], cap_texels: u32) -> Vec<bool> {
    let mut readbacks = vec![false; scenes.len()];
    // The presented pass is the last drawn colour pass:
    // a trailing depth-only pass reads no colour back.
    let final_colour = scenes
        .iter()
        .rposition(|scene| scene.target.as_ref().is_some_and(|t| t.data_addr != 0));
    if let Some(last) = final_colour {
        readbacks[last] = true;
    }
    if cap_texels == 0 {
        return readbacks;
    }
    for (index, scene) in scenes.iter().enumerate() {
        let Some(target) = scene.target.as_ref() else {
            continue;
        };
        // Only the latest pass at an address is its final
        // contents, which is what a writeback writes.
        if scenes[index + 1..].iter().any(|later| {
            later
                .target
                .as_ref()
                .is_some_and(|t| t.data_addr == target.data_addr)
        }) {
            continue;
        }
        // A raw multisample surface's resolved readback
        // is a picture, never writeback bytes for its
        // sample grid: only the final pass reads back.
        if raw_msaa(target) && Some(index) != final_colour {
            continue;
        }
        let texels = (target.width as u64).saturating_mul(target.height as u64);
        if texels <= cap_texels as u64 || painted_region_small(scenes, target, cap_texels) {
            readbacks[index] = true;
        }
    }
    readbacks
}

/// Whether the last draw into `target` painted a region
/// within the cap, by its region clip or viewport: the
/// shape a region writeback of a large target takes.
pub(super) fn painted_region_small(
    scenes: &[RenderScene], target: &RttTarget, cap_texels: u32,
) -> bool {
    let Some(draw) = scenes
        .iter()
        .rev()
        .find(|scene| {
            scene
                .target
                .as_ref()
                .is_some_and(|t| t.data_addr == target.data_addr)
        })
        .and_then(|scene| scene.draws.last())
    else {
        return false;
    };
    let small = |width: u64, height: u64| width.saturating_mul(height) <= cap_texels as u64;
    // The caller's region rule names the OUTSIDE mode's
    // rectangle; INSIDE bounds the paint the same way, so
    // either small rectangle reads back.
    if matches!(
        draw.region_clip.mode,
        vitars_platform::gpu::RegionClip::OUTSIDE | vitars_platform::gpu::RegionClip::INSIDE
    ) {
        let [x0, y0, x1, y1] = draw.region_clip.rect;
        if small(
            (x1.saturating_sub(x0) as u64).saturating_add(1),
            (y1.saturating_sub(y0) as u64).saturating_add(1),
        ) {
            return true;
        }
    }
    if draw.viewport_enable == SCE_GXM_VIEWPORT_DISABLED {
        return false;
    }
    let [xo, xs, yo, ys, ..] = draw.viewport;
    if ![xo, xs, yo, ys].iter().all(|value| value.is_finite()) {
        return false;
    }
    let span = |offset: f32, scale: f32| {
        let lo = (offset - scale.abs()).max(0.0);
        let hi = (offset + scale.abs()).max(0.0).ceil();
        (hi - lo).max(0.0) as u64
    };
    small(span(xo, xs), span(yo, ys))
}

/// Which passes retain their colour on the GPU: one a later
/// pass composes onto - exactly, or through the overlay
/// seed an overlapping target loads - samples or fills a
/// window from, and one still standing at the chain's end,
/// which becomes a retained surface for the next frame. A
/// pass nothing later reads and a depth store supersedes
/// pays no copy.
pub(super) fn chain_retains(scenes: &[RenderScene]) -> Vec<bool> {
    // Standing at the end, as `draw_chain` marks it: a depth
    // store overlapping a surface ends its standing.
    let mut standing = vec![true; scenes.len()];
    let mut ranges: Vec<(u32, u64)> = Vec::with_capacity(scenes.len());
    let final_colour = scenes
        .iter()
        .rposition(|scene| scene.target.as_ref().is_some_and(|t| t.data_addr != 0));
    for (index, scene) in scenes.iter().enumerate() {
        // A depth-only pass stands no colour surface, but
        // its depth store still supersedes earlier ones.
        match scene.target.as_ref() {
            Some(target) => ranges.push((target.data_addr, target_bytes(target))),
            None => ranges.push((0, 0)),
        }
        let keep = final_colour.filter(|final_at| index >= *final_at);
        let mut live: Vec<bool> = standing[..ranges.len()].to_vec();
        mark_depth_store_superseded(&ranges, &mut live, scene, crate::gpu_state::zls_on(), keep);
        standing[..ranges.len()].copy_from_slice(&live);
    }
    scenes
        .iter()
        .enumerate()
        .map(|(index, scene)| {
            let Some(target) = scene.target.as_ref() else {
                return false;
            };
            if standing[index] {
                return true;
            }
            let range = target_bytes(target);
            scenes[index + 1..].iter().any(|later| {
                later.target.as_ref().is_some_and(|t| {
                    retained_key(t) == retained_key(target)
                        || ranges_overlap(
                            t.data_addr,
                            target_bytes(t),
                            target.data_addr,
                            range,
                        )
                }) || later
                    .draws
                    .iter()
                    .filter_map(|draw| draw.gxp.as_ref())
                    .any(|gxp| {
                        gxp.textures
                            .iter()
                            .chain(gxp.vertex_textures.iter())
                            .any(|bound| {
                                ranges_overlap(
                                    bound.tex.data_addr,
                                    texture_guest_bytes(&bound.tex),
                                    target.data_addr,
                                    range,
                                )
                            })
                            || gxp
                                .mem_windows
                                .iter()
                                .chain(gxp.frag_mem_windows.iter())
                                .any(|window| {
                                    ranges_overlap(
                                        window.0,
                                        window.1.len() as u64,
                                        target.data_addr,
                                        range,
                                    )
                                })
                    })
            })
        })
        .collect()
}

/// Whether a pass stores its colour for no reader: the
/// render pass stores the single-sample attachment (and
/// the multisampled resolve target) unconditionally, so a
/// pass neither retained on the GPU nor read back to the
/// CPU - no later pass composes onto, samples or fills a
/// window from it, it does not stand for the next frame,
/// and no writeback or present names it - pays that store
/// whole for nothing. Counted, not yet spelled
/// discard-store: the timing line's passes and pixels
/// decide that split, as the depth-unused pair decides
/// the depthless one. A depth-only pass stores no colour
/// at all.
pub(super) fn colour_store_unread(depth_only: bool, retain_colour: bool, readback: bool) -> bool {
    !depth_only && !retain_colour && !readback
}

/// Colour surfaces kept across frames, keyed by the target's
/// whole identity - address, extent, pitch, format and
/// gamma - because any of those changing at the address is
/// a reinterpretation, not the same surface. The tiler loads
/// the colour surface at `sceGxmBeginScene`, so a target a
/// title accumulates into keeps what earlier frames put
/// there; clearing its first pass every frame is the one
/// loss nothing later can recover. The image is GPU-resident;
/// CPU bytes ride along only once materialised.
///
/// Records commit only when a whole chain drew: a refused
/// frame is drawn by the software chain instead, another
/// writer of these surfaces, so its named targets are
/// invalidated rather than left holding a pre-software or
/// intermediate image. Bounded by a byte cap (past it the
/// store clears wholesale, at chain end, never under a live
/// frame) and by age, so an address recycled long after its
/// last draw does not resurrect. Every removal hands the
/// GPU image to the caller's callback: at submission the
/// callback is the graveyard, which destroys or recycles
/// it only once the chain has drained, and at commit or
/// invalidation, where nothing submitted can still name
/// it, the callback recycles it by shape at once.
pub(super) struct RetainedTargets {
    pub(super) images: HashMap<RetainedKey, RetainedImage>,
    pub(super) bytes: usize,
    pub(super) frame: u64,
    seq: u64,
    /// Whole-store walks, cumulative and differenced per
    /// chain for the timing line, beside the held count.
    pub(super) scans: u64,
}

/// One retained surface's identity: address, stored extent,
/// pitch, format and gamma. A downscale or single-sample
/// surface stores its raster extent, so a title whose
/// multisampled world pass and single-sample overlay pass
/// share an address composes onto the same surface across
/// the change; a raw multisample surface stores its sample
/// grid, a different extent and so a different surface.
pub(super) type RetainedKey = (u32, u32, u32, u32, u32, bool);

pub(super) struct RetainedImage {
    pub(super) gpu: Option<ColourImage>,
    pub(super) cpu: Option<Arc<[u8]>>,
    /// Tight attachment bytes, the cap accounting.
    pub(super) bytes: usize,
    pub(super) touched: u64,
    /// Record order: a reformatted address keeps every
    /// surface drawn over it, and a later sample overlays
    /// them in this order, as live passes overlay within a
    /// frame.
    pub(super) seq: u64,
}

impl RetainedImage {
    pub(super) fn reference(&self, key: RetainedKey) -> Option<ColourRef> {
        self.gpu.as_ref().map(|gpu| gpu.reference(key.4))
    }
}

pub(super) fn retained_key(target: &RttTarget) -> RetainedKey {
    let (width, height) = stored_extent(target);
    (
        target.data_addr,
        width,
        height,
        target.stride_px,
        target.format,
        target.gamma,
    )
}

/// Retained colour cap: three 960x544 frames are about
/// 6 MiB, so this holds display buffers plus accumulation
/// atlases without letting a title that renders into
/// ever-new addresses grow the store without bound.
pub(super) const RETAINED_CAP: usize = 64 << 20;

/// Frames an untouched retained image survives.
pub(super) const RETAINED_TTL_FRAMES: u64 = 1800;

impl RetainedTargets {
    pub(super) fn new() -> Self {
        Self {
            images: HashMap::new(),
            bytes: 0,
            frame: 0,
            seq: 0,
            scans: 0,
        }
    }

    /// A new frame chain: age the store and drop images
    /// nothing has touched past the reclaim horizon.
    pub(super) fn begin_frame(&mut self, destroy: &mut dyn FnMut(ColourImage)) {
        self.scans += 1;
        self.frame += 1;
        let frame = self.frame;
        let expired: Vec<RetainedKey> = self
            .images
            .iter()
            .filter(|(_, image)| frame - image.touched > RETAINED_TTL_FRAMES)
            .map(|(key, _)| *key)
            .collect();
        for key in expired {
            if let Some(image) = self.images.remove(&key) {
                self.bytes -= image.bytes;
                if let Some(gpu) = image.gpu {
                    destroy(gpu);
                }
            }
        }
    }

    /// Whether the latest surface overlapping `key` is `key`
    /// itself, so a first pass into it loads its own image
    /// rather than a reformatted neighbour's.
    fn latest_is(&mut self, key: RetainedKey) -> bool {
        self.scans += 1;
        let range = surface_bytes(key.3, key.1, key.2, key.4);
        self.images
            .iter()
            .filter(|(other, _)| {
                ranges_overlap(
                    key.0,
                    range,
                    other.0,
                    surface_bytes(other.3, other.1, other.2, other.4),
                )
            })
            .max_by_key(|(_, image)| image.seq)
            .is_some_and(|(other, _)| *other == key)
    }

    /// A first pass into `key` starts from the retained image
    /// when one is held under that exact identity, and from
    /// `clear` when the image is new or the clear-every-frame
    /// knob asks for the old behaviour. An F11F11F10 surface
    /// seeds from the GPU image like any other; the seed
    /// forces its unstored alpha lane to one on the GPU.
    pub(super) fn start(
        &mut self,
        key: RetainedKey,
        clear: [f32; 4],
        clear_every_frame: bool,
    ) -> ColourStart {
        if clear_every_frame || !self.latest_is(key) {
            return ColourStart::Clear(clear);
        }
        match self.images.get_mut(&key) {
            Some(image) => {
                image.touched = self.frame;
                if let Some(gpu) = &image.gpu {
                    ColourStart::LoadGpu(gpu.reference(key.4))
                } else if let Some(cpu) = &image.cpu {
                    ColourStart::LoadCpu(cpu.clone())
                } else {
                    ColourStart::Clear(clear)
                }
            }
            None => ColourStart::Clear(clear),
        }
    }

    /// Every retained surface overlapping a sample's guest
    /// range, in record order: the address may have been
    /// reformatted since an earlier frame drew the wider
    /// surface a descriptor still names, and the overlay of
    /// both is what guest memory holds, exactly as live
    /// passes overlay within a frame.
    pub(super) fn sample_overlay_keys(&mut self, addr: u32, range: u64) -> Vec<RetainedKey> {
        self.scans += 1;
        let mut keys: Vec<RetainedKey> = self
            .images
            .keys()
            .filter(|key| {
                ranges_overlap(
                    addr,
                    range,
                    key.0,
                    surface_bytes(key.3, key.1, key.2, key.4),
                )
            })
            .copied()
            .collect();
        keys.sort_by_key(|key| self.images[key].seq);
        for key in &keys {
            self.images.get_mut(key).expect("key listed").touched = self.frame;
        }
        keys
    }

    /// Keep a drawn pass's retained image as its target's
    /// surface for the next frame. An overlapping surface
    /// under another identity stays: a later descriptor may
    /// still name the wider view, and the overlay in record
    /// order is what guest memory holds. An image larger
    /// than the whole cap is not kept, and returns through
    /// `destroy` like a replaced one.
    pub(super) fn record(
        &mut self,
        key: RetainedKey,
        gpu: Option<ColourImage>,
        cpu: Option<Arc<[u8]>>,
        bytes: usize,
        destroy: &mut dyn FnMut(ColourImage),
    ) {
        if bytes > RETAINED_CAP {
            if let Some(old) = self.images.remove(&key) {
                self.bytes -= old.bytes;
                if let Some(old_gpu) = old.gpu {
                    destroy(old_gpu);
                }
            }
            if let Some(gpu) = gpu {
                destroy(gpu);
            }
            return;
        }
        let replaced = self.images.get(&key).map_or(0, |image| image.bytes);
        if self.bytes - replaced + bytes > RETAINED_CAP {
            for (_, old) in self.images.drain() {
                if let Some(old_gpu) = old.gpu {
                    destroy(old_gpu);
                }
            }
            self.bytes = 0;
        } else if let Some(old) = self.images.remove(&key) {
            self.bytes -= old.bytes;
            if let Some(old_gpu) = old.gpu {
                destroy(old_gpu);
            }
        }
        self.bytes += bytes;
        self.seq += 1;
        let seq = self.seq;
        self.images.insert(
            key,
            RetainedImage {
                gpu,
                cpu,
                bytes,
                touched: self.frame,
                seq,
            },
        );
    }

    /// Take the GPU image held under `key` where it is the
    /// named handle: an in-place load's ownership transfer
    /// at its pass's finish, before the colour write
    /// retires overlapping retained surfaces. The entry
    /// stays for its CPU snapshot until commit replaces it.
    pub(super) fn take_gpu(&mut self, image: vk::Image) -> Option<ColourImage> {
        self.scans += 1;
        self.images
            .values_mut()
            .find(|entry| {
                entry.gpu.as_ref().is_some_and(|gpu| gpu.image == image)
            })
            .and_then(|entry| entry.gpu.take())
    }

    /// Empty the store, destroying every GPU image: the
    /// renderer's drop, after its idle.
    pub(super) fn discard(&mut self, destroy: &mut dyn FnMut(ColourImage)) {
        self.bytes = 0;
        for (_, image) in self.images.drain() {
            if let Some(gpu) = image.gpu {
                destroy(gpu);
            }
        }
    }

    /// Drop every retained surface overlapping a named
    /// target: a frame this renderer refused was drawn by
    /// another writer, so nothing retained under its targets
    /// is still the surface.
    pub(super) fn invalidate(&mut self, target: &RttTarget, destroy: &mut dyn FnMut(ColourImage)) {
        let range = target_bytes(target);
        self.invalidate_range(target.data_addr, range, destroy);
    }

    /// Drop every retained surface overlapping a guest range:
    /// a refused frame's depth surface is another writer of
    /// that memory too.
    pub(super) fn invalidate_range(
        &mut self,
        addr: u32,
        range: u64,
        destroy: &mut dyn FnMut(ColourImage),
    ) {
        self.invalidate_range_except_addr(addr, range, None, destroy);
    }

    /// As `invalidate_range`, sparing the retained colour
    /// at `keep_addr`: the final composite a depth store
    /// aliases, which stays the presented picture.
    pub(super) fn invalidate_range_except_addr(
        &mut self,
        addr: u32,
        range: u64,
        keep_addr: Option<u32>,
        destroy: &mut dyn FnMut(ColourImage),
    ) {
        self.scans += 1;
        let dropped: Vec<RetainedKey> = self
            .images
            .keys()
            .filter(|key| {
                Some(key.0) != keep_addr
                    && ranges_overlap(
                    addr,
                    range,
                    key.0,
                    surface_bytes(key.3, key.1, key.2, key.4),
                )
            })
            .copied()
            .collect();
        for key in dropped {
            if let Some(image) = self.images.remove(&key) {
                self.bytes -= image.bytes;
                if let Some(gpu) = image.gpu {
                    destroy(gpu);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_scans_count_every_store_walk() {
        let mut retained = RetainedTargets::new();
        let key = (0x1000, 64, 64, 64, 0, false);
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
        assert_eq!(retained.images.len(), 1);
    }
}
