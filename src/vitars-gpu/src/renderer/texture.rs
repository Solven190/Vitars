//! Guest textures and samplers, written from zero for the
//! refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! One place spells how a bound guest texture becomes a
//! sampled image, so no recording site re-derives a rule a
//! speckled road or a yellow grade once taught:
//!
//! - the descriptor judges whole, in the proven order: the
//!   shape the sampler can name (a cube sampler takes six
//!   square faces or replicates one flat face over them, a
//!   2D sampler takes face 0 of a cube), then the retained
//!   claims on unwritten guest bytes, then the address
//!   modes. A shape no spelling carries and a claim no
//!   substitution served refuse as `Texture`; an address
//!   mode past the guest's eight refuses as `SamplerState`;
//! - format conversion is a table, not a ladder: the
//!   decoded seam and the gamma ask name the upload format
//!   in one row each, gamma selecting the sRGB spelling for
//!   the byte seam alone, because gamma is a property of
//!   colour and nothing on a float seam is colour. A
//!   descriptor naming retained bytes in another base
//!   format at the surface's own texel width routes its
//!   four byte lanes whole or decodes its packed lanes
//!   per texel in the conversion shader spelled here; a
//!   texel width the surface's does not match spells
//!   nothing yet. The one
//!   respelling is RG32F as half float, only where a linear
//!   ask meets a device that cannot filter the 32-bit
//!   lanes but can sample, receive and filter the half
//!   lanes: precision traded for the interpolation the
//!   guest asked for, never where the guest points;
//! - the sampler spells the guest ask downgraded only by
//!   what the format cannot filter on this device: linear
//!   where asked and supported, nearest otherwise, never a
//!   refusal. Anisotropy rides only where minification
//!   filters linearly through the mips, the LOD clamp
//!   stands inside the chain, and the border is
//!   transparent black, as full-border clamp reads it;
//! - mip verdicts read the guest, not a guess: a texture
//!   the guest gave one level gets no invented chain, a
//!   declared chain stops at the declared count, the
//!   guest's own levels upload as written where the
//!   snapshot held them whole, and a chain nobody authored
//!   generates on the GPU where the device blits it
//!   linearly, on the CPU for the byte seam where it
//!   cannot, and not at all for a float seam neither
//!   carries, which keeps its one level rather than
//!   refusing a scene that drew before. A video frame
//!   never gets a chain: it is drawn once at 1:1;
//! - upload staging lands in the frame slot's ring piece
//!   by piece at each piece's alignment, judged whole
//!   against the cap before the head moves, and every
//!   layer's copy reads its face's one staging, a
//!   replicated face included. The CPU chain averages
//!   area-weighted, odd rows and columns at their true
//!   weight, sRGB colour in linear light as the hardware
//!   sampler filtering an sRGB image does, alpha plain.
//!
//! What this file does not do yet, named: guest draws do
//! not record through it (the retained and direct binds,
//! the compressed passthrough and the GPU transcodes are
//! the recording slice's, beside pipeline creation), and
//! no Vulkan handles live here; the caller spells
//! [`UploadFormat`] and [`SamplerState`] into its create
//! infos and records the copies the upload plan names, as
//! `draw` already judges the binds.

use vitars_platform::gpu::TexelSeam;

use super::msaa::grid_scale;
use super::state::ColourKind;
use super::vertex::{Refusal, refuse};
use crate::renderer::refusal::IneligibleReason;

/// How one decoded texel seam uploads. Plain values: the
/// recording judgement spells the Vulkan format from this,
/// and the dual-run comparison maps it back against the
/// proven spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UploadFormat {
    Rgba8Unorm,
    Rgba8Srgb,
    Rgba16Float,
    Rg32Float,
    /// The RG32F lanes respelled as half float where a
    /// linear ask needs filtering the device cannot do at
    /// 32 bits. Staging carries four bytes a texel.
    Rg16Float,
}

impl UploadFormat {
    /// Bytes one texel of this format occupies in staging
    /// and in the image.
    pub fn staging_bytes(self) -> usize {
        match self {
            UploadFormat::Rgba8Unorm | UploadFormat::Rgba8Srgb | UploadFormat::Rg16Float => 4,
            UploadFormat::Rgba16Float | UploadFormat::Rg32Float => 8,
        }
    }

    /// Whether the sampler sRGB-decodes this format's
    /// texels before filtering, the gamma ask's spelling.
    pub fn is_srgb(self) -> bool {
        self == UploadFormat::Rgba8Srgb
    }
}

/// The format conversion table: one row per decoded seam
/// and gamma ask. Gamma selects the sRGB spelling for
/// the byte seam alone; there is no sRGB float format and
/// none is needed, because nothing that reaches a float
/// seam is colour.
const FORMAT_TABLE: [(TexelSeam, bool, UploadFormat); 6] = [
    (TexelSeam::Rgba8, false, UploadFormat::Rgba8Unorm),
    (TexelSeam::Rgba8, true, UploadFormat::Rgba8Srgb),
    (TexelSeam::Rgba16Float, false, UploadFormat::Rgba16Float),
    (TexelSeam::Rgba16Float, true, UploadFormat::Rgba16Float),
    (TexelSeam::Rg32Float, false, UploadFormat::Rg32Float),
    (TexelSeam::Rg32Float, true, UploadFormat::Rg32Float),
];

/// The upload format one seam and gamma ask spell.
pub fn upload_format(seam: TexelSeam, gamma: bool) -> UploadFormat {
    FORMAT_TABLE
        .iter()
        .find(|(row_seam, row_gamma, _)| *row_seam == seam && *row_gamma == gamma)
        .map(|(_, _, format)| *format)
        .expect("every seam and gamma ask has a row")
}

/// How a descriptor reads a retained surface's bytes:
/// the four-byte spellings name one surface texel
/// whole, and the plane spellings narrower than the
/// surface texel - U8 and U16 - and the float lane
/// F32/F32M decode the reconstructed byte rows at
/// their own texel width, the reconstruction standing
/// in four-byte words the conversion reads across.
/// A wider texel or another narrow spelling shifts
/// every later texel's bytes across surface texels
/// and spells nothing here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RetainedSpelling {
    /// Four byte lanes routed whole by the selector,
    /// normalised: past the four routings the identity
    /// stands, as the guest decode spells it.
    Routed(u32),
    /// Packed lanes decoded per texel by the
    /// conversion pass, at the selector normalised the
    /// way that format's routing reads it.
    Convert { base_format: u32, selector: u32 },
}

/// The retained spelling one descriptor declares, or
/// `None` where no spelling here reads the surface
/// whole. The selector stands in the descriptor's
/// selector bits, as the capture carries it.
pub fn retained_spelling(base_format: u32, swizzle: u32) -> Option<RetainedSpelling> {
    let selector = (swizzle >> 12) & 0x7;
    Some(match base_format {
        // U8U8U8U8 and its four-byte siblings: the
        // lanes themselves, permuted by the selector.
        0x0c | 0x14 | 0x16 => RetainedSpelling::Routed(if selector <= 3 { selector } else { 0 }),
        // U2U10U10U10 and X8U24: selector 1 alone
        // swaps the outer lanes.
        0x0e | 0x15 => RetainedSpelling::Convert {
            base_format,
            selector: u32::from(selector == 1),
        },
        // U16U16: the two-lane routing, its last two
        // selector values the identity.
        0x0f => RetainedSpelling::Convert {
            base_format,
            selector: if selector <= 5 { selector } else { 0 },
        },
        // U32: the one-lane routing, every selector
        // value its own.
        0x17 => RetainedSpelling::Convert {
            base_format,
            selector,
        },
        // The plane spellings at a colour base: U8,
        // U16 and the float lane, one lane under its
        // selector routing whole, decoding the
        // reconstructed bytes at their own width.
        0x00 | 0x09 | 0x12 | 0x13 => RetainedSpelling::Convert {
            base_format,
            selector,
        },
        // The packed two-byte spellings over a retained
        // surface of any kind: the reconstruction stands
        // in guest bytes and the decode expands the
        // lanes the descriptor names, the four-lane
        // packed forms under the four-lane selector, the
        // outer-lane forms swapping at selector 1 alone,
        // and the two-lane forms under the two-lane
        // routing. The signed forms are wide: their
        // lanes stand below zero whole in the float
        // image, never clamped through the byte seam.
        0x02 | 0x03 => RetainedSpelling::Convert {
            base_format,
            selector: if selector <= 3 { selector } else { 0 },
        },
        0x04..=0x06 => RetainedSpelling::Convert {
            base_format,
            selector: u32::from(selector == 1),
        },
        0x07 | 0x08 => RetainedSpelling::Convert {
            base_format,
            selector: if selector <= 5 { selector } else { 0 },
        },
        // The one-lane signed and float spellings beside
        // U8 and U16, wide whole.
        0x01 | 0x0a | 0x0b => RetainedSpelling::Convert {
            base_format,
            selector,
        },
        // The three-byte spellings, opaque, the outer
        // lanes swapping at selector 1 alone; the signed
        // form is wide.
        0x98 | 0x99 => RetainedSpelling::Convert {
            base_format,
            selector: u32::from(selector == 1),
        },
        // The eight-byte spellings: four half, unorm or
        // signed lanes under the four-lane selector, and
        // two word lanes under the two-lane routing. The
        // half form decodes into the float image whole;
        // the signed form is wide.
        0x1b..=0x1d => RetainedSpelling::Convert {
            base_format,
            selector: if selector <= 3 { selector } else { 0 },
        },
        0x1e | 0x1f => RetainedSpelling::Convert {
            base_format,
            selector: if selector <= 5 { selector } else { 0 },
        },
        // The wide four-byte spellings: signed and
        // float lanes a byte image would clamp away,
        // decoded whole into the float image. The
        // four-lane signed spelling routes by the
        // four-lane selector, the two-lane spellings
        // by the two-lane selector, the one-lane
        // spellings by the one-lane selector, and the
        // packed float spellings swap their outer
        // lanes at selector 1 alone.
        0x0d => RetainedSpelling::Convert {
            base_format,
            selector: if selector <= 3 { selector } else { 0 },
        },
        0x10 | 0x11 => RetainedSpelling::Convert {
            base_format,
            selector: if selector <= 5 { selector } else { 0 },
        },
        0x18 => RetainedSpelling::Convert {
            base_format,
            selector,
        },
        0x19 | 0x1a | 0x9a => RetainedSpelling::Convert {
            base_format,
            selector: u32::from(selector == 1),
        },
        _ => return None,
    })
}

/// Whether one conversion spelling decodes into the
/// float image whole: the wide four-byte bases, whose
/// signed and float lanes no byte image carries. The
/// packed byte spellings and the narrower plane
/// spellings decode to the byte image instead, gamma
/// reading it through the sRGB spelling.
pub fn convert_is_wide(base_format: u32) -> bool {
    matches!(
        base_format,
        0x01 | 0x06
            | 0x08
            | 0x0a
            | 0x0b
            | 0x0d
            | 0x10
            | 0x11
            | 0x12
            | 0x13
            | 0x18
            | 0x19
            | 0x1a
            | 0x1b
            | 0x1d
            | 0x99
            | 0x9a
    )
}

/// The conversion shader for one packed spelling: a
/// fullscreen triangle loading the reconstructed
/// guest bytes whole - one four-byte word a texel at
/// the surface's width, the word a narrower texel
/// stands in where the plane spellings read across
/// it - and writing the texel the descriptor
/// declares, quantised to the byte as the guest
/// decode spells it, so the UNORM store lands exact.
/// The byte lanes recover from the normalised load
/// scaled back and rounded, which is the byte the
/// surface held; the float lane stands whole.
pub fn retained_convert_wgsl(base_format: u32, selector: u32, float_output: bool) -> String {
    convert_wgsl(base_format, selector, float_output, ConvertSource::Raw)
}

/// The conversion shader reading the reconstructed
/// guest rows from the patch scratch whole: the
/// plane and byte patches already landed every
/// guest byte in those rows, so the decode reads
/// them where they stand instead of the rows
/// copying back into a raw image for the decode to
/// load. The scratch row's word width rides push
/// constants, as the direct seed's does, so one
/// pipeline decodes every extent.
pub fn scratch_convert_wgsl(base_format: u32, selector: u32, float_output: bool) -> String {
    convert_wgsl(base_format, selector, float_output, ConvertSource::Scratch)
}

/// The direct conversion shader for one spelling over
/// the retained surfaces standing in record order: a
/// fullscreen triangle addressing every descriptor
/// byte in guest space at the pushed descriptor pitch
/// - neither the surfaces' pitch nor their texel
/// width owed - gathering that byte from the last
/// source whose tight rows hold it, encoding that
/// texel to its guest bytes whole and taking the
/// byte's lane, then decoding the assembled texel
/// under the descriptor spelling once, selector and
/// all. No raw image, crop, patch or buffer roundtrip
/// stands between the surfaces and the owned image.
/// Each source reads through its plain view whole, so
/// a gamma surface's stored texels encode as the
/// bytes they stand, never sRGB-decoded first. One
/// aligned source loads one texel a descriptor texel
/// whole instead of gathering its bytes one by one,
/// sources walking the descriptor's rows at their own
/// pitch load by column and row whole, and an
/// unaligned gather loads each four-byte word its
/// last writer holds whole in one texel, falling back
/// to that word's bytes at a writer boundary or a
/// tight row's edge.
/// `sources` names each surface's guest format, kind
/// and guest bytes a texel in record order;
/// `desc_bpp` is the descriptor texel's guest width.
pub fn direct_convert_wgsl(
    base_format: u32,
    selector: u32,
    float_output: bool,
    sources: &[(u32, ColourKind, u32)],
    desc_bpp: u32,
    aligned: bool,
    row_aligned: bool,
) -> String {
    convert_wgsl(
        base_format,
        selector,
        float_output,
        ConvertSource::Direct {
            sources: sources.to_vec(),
            desc_bpp,
            aligned,
            row_aligned,
        },
    )
}

/// The direct seed shader for one spelling: a
/// fullscreen triangle inside the guest pass painting
/// every attachment sample from the scratch rows its
/// byte groups painted, decoding the target's own
/// descriptor spelling whole - the plain word where
/// `base_format` names the four byte lanes, the raw
/// word pair where it names no descriptor at all. A
/// raw seed names its sample, so each stored grid
/// texel lands in its own sample; a resolved seed
/// paints its texel into every sample alike, as the
/// contract seed it replaces spelled the picture. The
/// scratch row's word width rides push constants, so
/// one pipeline paints every extent. A gamma picture
/// decodes its stored bytes through the exact sRGB
/// table below, the linear values its sRGB view load
/// spelled, and an alpha fix forces the lane its
/// guest format never stored.
pub fn seed_direct_wgsl(
    base_format: u32,
    selector: u32,
    colour: ColourKind,
    alpha_fix: bool,
    samples: u32,
    raw: bool,
) -> String {
    convert_wgsl(
        base_format,
        selector,
        colour == ColourKind::Float16,
        ConvertSource::Seed {
            colour,
            alpha_fix,
            samples,
            raw,
        },
    )
}

/// Where a conversion's guest texel stands: the
/// reconstructed raw rows, the retained surfaces
/// themselves at their pushed byte offsets, or the
/// seed scratch rows a direct seed paints its
/// samples from.
enum ConvertSource {
    Raw,
    Scratch,
    Direct {
        sources: Vec<(u32, ColourKind, u32)>,
        desc_bpp: u32,
        aligned: bool,
        row_aligned: bool,
    },
    Seed {
        colour: ColourKind,
        alpha_fix: bool,
        samples: u32,
        raw: bool,
    },
}

fn convert_wgsl(
    base_format: u32,
    selector: u32,
    float_output: bool,
    source: ConvertSource,
) -> String {
    // The lane routings, byte and float spellings of the
    // same selector tables.
    let swizzle1 = |lane: &str| match selector {
        0 => format!("vec4<u32>({lane}, 0u, 0u, 255u)"),
        1 => format!("vec4<u32>({lane}, 0u, 0u, 0u)"),
        2 => format!("vec4<u32>({lane}, 255u, 255u, 255u)"),
        3 => format!("vec4<u32>({lane}, {lane}, {lane}, {lane})"),
        4 => format!("vec4<u32>({lane}, {lane}, {lane}, 0u)"),
        5 => format!("vec4<u32>({lane}, {lane}, {lane}, 255u)"),
        6 => format!("vec4<u32>(0u, 0u, 0u, {lane})"),
        _ => format!("vec4<u32>(255u, 255u, 255u, {lane})"),
    };
    let swizzle2 = |r: &str, g: &str| match selector {
        1 => format!("vec4<u32>({r}, {g}, 0u, 0u)"),
        2 => format!("vec4<u32>({r}, {r}, {r}, {g})"),
        3 => format!("vec4<u32>({g}, {g}, {g}, {r})"),
        4 => format!("vec4<u32>({r}, {g}, {r}, {g})"),
        5 => format!("vec4<u32>({g}, {r}, 0u, 0u)"),
        _ => format!("vec4<u32>({r}, {g}, 0u, 255u)"),
    };
    let swizzle4 = |lanes: [String; 4]| {
        let routed = match selector {
            1 => [2, 1, 0, 3],
            2 => [3, 2, 1, 0],
            3 => [1, 2, 3, 0],
            _ => [0, 1, 2, 3],
        };
        format!(
            "vec4<u32>({}, {}, {}, {})",
            lanes[routed[0]], lanes[routed[1]], lanes[routed[2]], lanes[routed[3]]
        )
    };
    let swizzle1f = |lane: &str| match selector {
        0 => format!("vec4<f32>({lane}, 0.0, 0.0, 1.0)"),
        1 => format!("vec4<f32>({lane}, 0.0, 0.0, 0.0)"),
        2 => format!("vec4<f32>({lane}, 1.0, 1.0, 1.0)"),
        3 => format!("vec4<f32>({lane}, {lane}, {lane}, {lane})"),
        4 => format!("vec4<f32>({lane}, {lane}, {lane}, 0.0)"),
        5 => format!("vec4<f32>({lane}, {lane}, {lane}, 1.0)"),
        6 => format!("vec4<f32>(0.0, 0.0, 0.0, {lane})"),
        _ => format!("vec4<f32>(1.0, 1.0, 1.0, {lane})"),
    };
    let swizzle2f = |r: &str, g: &str| match selector {
        1 => format!("vec4<f32>({r}, {g}, 0.0, 0.0)"),
        2 => format!("vec4<f32>({r}, {r}, {r}, {g})"),
        3 => format!("vec4<f32>({g}, {g}, {g}, {r})"),
        4 => format!("vec4<f32>({r}, {g}, {r}, {g})"),
        5 => format!("vec4<f32>({g}, {r}, 0.0, 0.0)"),
        _ => format!("vec4<f32>({r}, {g}, 0.0, 1.0)"),
    };
    let swizzle4f = |lanes: [String; 4]| {
        let routed = match selector {
            1 => [2, 1, 0, 3],
            2 => [3, 2, 1, 0],
            3 => [1, 2, 3, 0],
            _ => [0, 1, 2, 3],
        };
        format!(
            "vec4<f32>({}, {}, {}, {})",
            lanes[routed[0]], lanes[routed[1]], lanes[routed[2]], lanes[routed[3]]
        )
    };
    // Shared lane helpers, spelled once where a decode
    // names them: the byte reductions the proven decode
    // tables (half, small float, shared exponent and
    // signed lanes clamped to the byte on the bits) and
    // the float lanes whole.
    let helpers = "\
        fn unorm16_byte(h: u32) -> u32 { return (h * 255u + 32767u) / 65535u; }\n\
        fn snorm16_byte(h: u32) -> u32 {\n\
        \x20   let s = select(h, 0u, h >= 32768u);\n\
        \x20   return (s * 255u + 16383u) / 32767u;\n\
        }\n\
        fn snorm16(h: u32) -> f32 {\n\
        \x20   let s = select(f32(h), f32(h) - 65536.0, h >= 32768u);\n\
        \x20   return max(s / 32767.0, -1.0);\n\
        }\n\
        fn snorm8(b: u32) -> f32 {\n\
        \x20   let s = select(f32(b), f32(b) - 256.0, b >= 128u);\n\
        \x20   return max(s / 127.0, -1.0);\n\
        }\n\
        fn snorm8_byte(b: u32) -> u32 {\n\
        \x20   let s = select(b, 0u, b >= 128u);\n\
        \x20   return (s * 255u + 63u) / 127u;\n\
        }\n\
        fn half_byte(h: u32) -> u32 {\n\
        \x20   let exp = min((h >> 10u) & 0x1fu, 15u);\n\
        \x20   let shift = 25u - exp;\n\
        \x20   let byte = min(((1024u + (h & 0x3ffu)) * 255u + (1u << (shift - 1u))) >> shift, 255u);\n\
        \x20   return select(0u, byte, h <= 0x7c00u);\n\
        }\n\
        fn small_float(v: u32, mant: u32) -> f32 {\n\
        \x20   let exp = v >> mant;\n\
        \x20   let frac = v & ((1u << mant) - 1u);\n\
        \x20   if exp == 0u { return f32(frac) * exp2(-14.0 - f32(mant)); }\n\
        \x20   return bitcast<f32>(((exp + 112u) << 23u) | (frac << (23u - mant)));\n\
        }\n\
        fn float_byte(x: f32) -> u32 {\n\
        \x20   return u32(floor(clamp(x, 0.0, 1.0) * 255.0 + 0.5));\n\
        }\n\
        fn unorm32_byte(w: u32) -> u32 {\n\
        \x20   let x = f32(w) / 4294967295.0 * 255.0;\n\
        \x20   let f = floor(x);\n\
        \x20   return u32(f) + select(0u, 1u, x - f >= 0.5);\n\
        }\n";
    // The guest texel's first word stands in `w`, its
    // second in `w2` where the texel is eight bytes or
    // three bytes crossing a word; narrower texels read
    // the half or byte they stand on in the word.
    let direct = matches!(source, ConvertSource::Direct { .. });
    let (raw_at, word) = match (direct, base_format) {
        // Direct: the assembled guest word holds this texel alone,
        // its narrow lanes standing in the low bytes.
        (true, 0x00 | 0x01) => ("", "(w & 0xffu)".to_string()),
        (true, 0x02..=0x0b) => ("", "(w & 0xffffu)".to_string()),
        (true, _) => ("", "w".to_string()),
        (false, 0x00 | 0x01) => (
            "vec2<i32>(i32(pos.x) / 4, i32(pos.y))",
            "((w >> ((u32(pos.x) % 4u) * 8u)) & 0xffu)".to_string(),
        ),
        (false, 0x02..=0x0b) => (
            "vec2<i32>(i32(pos.x) / 2, i32(pos.y))",
            "((w >> ((u32(pos.x) % 2u) * 16u)) & 0xffffu)".to_string(),
        ),
        (false, _) => ("vec2<i32>(pos.xy)", "w".to_string()),
    };
    // One byte of a three-byte texel: across the raw
    // words where the reconstruction stands, the guest
    // word's own byte where the surface reads direct.
    let guest_byte = |i: u32| {
        if direct {
            format!("((w >> {}u) & 0xffu)", i * 8)
        } else {
            format!("guest_byte(u32(pos.x) * 3u + {i}u, i32(pos.y))")
        }
    };
    let h = word.as_str();
    // Byte decode: the descriptor's lanes reduced to the
    // byte exactly as the proven decode spells them,
    // packed lanes truncating over their range.
    let byte_decode = match base_format {
        0x0e => {
            let ten =
                |sh: u32| format!("u32(floor(f32((w >> {sh}u) & 0x3ffu) / 1023.0 * 255.0 + 0.5))");
            let alpha = "((w >> 30u) & 0x3u) * 85u";
            if selector == 1 {
                format!("vec4<u32>({}, {}, {}, {alpha})", ten(20), ten(10), ten(0))
            } else {
                format!("vec4<u32>({}, {}, {}, {alpha})", ten(0), ten(10), ten(20))
            }
        }
        0x0f => swizzle2("unorm16_byte(w & 0xffffu)", "unorm16_byte(w >> 16u)"),
        0x10 => swizzle2("snorm16_byte(w & 0xffffu)", "snorm16_byte(w >> 16u)"),
        0x11 => swizzle2("half_byte(w & 0xffffu)", "half_byte(w >> 16u)"),
        0x15 => {
            let depth = "u32(floor(f32(w & 0xffffffu) / 16777215.0 * 255.0 + 0.5))";
            if selector == 1 {
                format!("vec4<u32>({depth}, w >> 24u, 0u, 255u)")
            } else {
                format!("vec4<u32>(w >> 24u, {depth}, 0u, 255u)")
            }
        }
        0x00 => swizzle1(h),
        0x01 => swizzle1(&format!("snorm8_byte({h})")),
        0x09 => swizzle1(&format!("unorm16_byte({h})")),
        0x0a => swizzle1(&format!("snorm16_byte({h})")),
        0x0b => swizzle1(&format!("half_byte({h})")),
        0x12 => swizzle1("float_byte(bitcast<f32>(w))"),
        0x13 => swizzle1("float_byte(abs(bitcast<f32>(w)))"),
        0x17 => swizzle1("unorm32_byte(w)"),
        0x18 => swizzle1("float_byte(max(f32(bitcast<i32>(w)) / 2147483647.0, -1.0))"),
        0x02 => swizzle4([
            format!("((({h} & 0xfu) * 255u) / 15u)"),
            format!("(((({h} >> 4u) & 0xfu) * 255u) / 15u)"),
            format!("(((({h} >> 8u) & 0xfu) * 255u) / 15u)"),
            format!("(((({h} >> 12u) & 0xfu) * 255u) / 15u)"),
        ]),
        0x03 => swizzle4([
            format!("((({h} & 0x3u) * 255u) / 3u)"),
            format!("(((({h} >> 2u) & 0x7u) * 255u) / 7u)"),
            format!("(((({h} >> 5u) & 0x7u) * 255u) / 7u)"),
            format!("({h} >> 8u)"),
        ]),
        0x04 => {
            let lane = |sh: u32| format!("(((({h} >> {sh}u) & 0x1fu) * 255u) / 31u)");
            let alpha = format!("select(0u, 255u, {h} >= 0x8000u)");
            if selector == 1 {
                format!("vec4<u32>({}, {}, {}, {alpha})", lane(10), lane(5), lane(0))
            } else {
                format!("vec4<u32>({}, {}, {}, {alpha})", lane(0), lane(5), lane(10))
            }
        }
        0x05 => {
            let hi = format!("(((({h} >> 11u) & 0x1fu) * 255u) / 31u)");
            let g = format!("(((({h} >> 5u) & 0x3fu) * 255u) / 63u)");
            let lo = format!("((({h} & 0x1fu) * 255u) / 31u)");
            if selector == 1 {
                format!("vec4<u32>({hi}, {g}, {lo}, 255u)")
            } else {
                format!("vec4<u32>({lo}, {g}, {hi}, 255u)")
            }
        }
        0x06 => {
            let signed5 = |sh: u32| {
                format!(
                    "u32(floor(clamp(snorm5_lane(({h} >> {sh}u) & 0x1fu), 0.0, 1.0) * 255.0 + 0.5))"
                )
            };
            let lo = format!("((({h} & 0x3fu) * 255u) / 63u)");
            if selector == 1 {
                format!("vec4<u32>({}, {}, {lo}, 255u)", signed5(11), signed5(6))
            } else {
                format!("vec4<u32>({lo}, {}, {}, 255u)", signed5(6), signed5(11))
            }
        }
        0x07 => swizzle2(&format!("({h} & 0xffu)"), &format!("({h} >> 8u)")),
        0x08 => swizzle2(
            &format!("snorm8_byte({h} & 0xffu)"),
            &format!("snorm8_byte({h} >> 8u)"),
        ),
        0x98 | 0x99 => {
            // Three bytes across the word boundary: byte
            // `i` of the texel stands at guest offset
            // `pos.x * 3 + i` in the tight row.
            let byte = |i: u32| {
                if base_format == 0x99 {
                    format!("snorm8_byte({})", guest_byte(i))
                } else {
                    guest_byte(i)
                }
            };
            if selector == 1 {
                format!("vec4<u32>({}, {}, {}, 255u)", byte(2), byte(1), byte(0))
            } else {
                format!("vec4<u32>({}, {}, {}, 255u)", byte(0), byte(1), byte(2))
            }
        }
        0x0c | 0x14 | 0x16 => swizzle4([
            "(w & 0xffu)".to_string(),
            "((w >> 8u) & 0xffu)".to_string(),
            "((w >> 16u) & 0xffu)".to_string(),
            "(w >> 24u)".to_string(),
        ]),
        0x0d => swizzle4([
            "snorm8_byte(w & 0xffu)".to_string(),
            "snorm8_byte((w >> 8u) & 0xffu)".to_string(),
            "snorm8_byte((w >> 16u) & 0xffu)".to_string(),
            "snorm8_byte(w >> 24u)".to_string(),
        ]),
        0x19 => {
            let lane = |sh: u32| format!("float_byte(f32((w >> {sh}u) & 0x1ffu) * se5_scale)");
            if selector == 1 {
                format!("vec4<u32>({}, {}, {}, 255u)", lane(18), lane(9), lane(0))
            } else {
                format!("vec4<u32>({}, {}, {}, 255u)", lane(0), lane(9), lane(18))
            }
        }
        0x1a => {
            let lanes = [
                "float_byte(small_float(w & 0x7ffu, 6u))",
                "float_byte(small_float((w >> 11u) & 0x7ffu, 6u))",
                "float_byte(small_float((w >> 22u) & 0x3ffu, 5u))",
            ];
            if selector == 1 {
                format!("vec4<u32>({}, {}, {}, 255u)", lanes[2], lanes[1], lanes[0])
            } else {
                format!("vec4<u32>({}, {}, {}, 255u)", lanes[0], lanes[1], lanes[2])
            }
        }
        0x9a => {
            let lane = |sh: u32| format!("float_byte(small_float((w >> {sh}u) & 0x3ffu, 5u))");
            let alpha = "((w >> 30u) & 0x3u) * 85u";
            if selector == 1 {
                format!(
                    "vec4<u32>({}, {}, {}, {alpha})",
                    lane(20),
                    lane(10),
                    lane(0)
                )
            } else {
                format!(
                    "vec4<u32>({}, {}, {}, {alpha})",
                    lane(0),
                    lane(10),
                    lane(20)
                )
            }
        }
        0x1b => swizzle4([
            "half_byte(w & 0xffffu)".to_string(),
            "half_byte(w >> 16u)".to_string(),
            "half_byte(w2 & 0xffffu)".to_string(),
            "half_byte(w2 >> 16u)".to_string(),
        ]),
        0x1c => swizzle4([
            "unorm16_byte(w & 0xffffu)".to_string(),
            "unorm16_byte(w >> 16u)".to_string(),
            "unorm16_byte(w2 & 0xffffu)".to_string(),
            "unorm16_byte(w2 >> 16u)".to_string(),
        ]),
        0x1d => swizzle4([
            "snorm16_byte(w & 0xffffu)".to_string(),
            "snorm16_byte(w >> 16u)".to_string(),
            "snorm16_byte(w2 & 0xffffu)".to_string(),
            "snorm16_byte(w2 >> 16u)".to_string(),
        ]),
        0x1e => swizzle2(
            "float_byte(bitcast<f32>(w))",
            "float_byte(bitcast<f32>(w2))",
        ),
        0x1f => swizzle2("unorm32_byte(w)", "unorm32_byte(w2)"),
        _ => swizzle1("unorm32_byte(w)"),
    };
    // Float decode: the wide lanes whole, signed and HDR
    // unclamped, as a sample of the descriptor reads
    // them; a narrow spelling decoded for a float
    // attachment quantises to the byte first, as the
    // proven seed decode spells it.
    let float_decode = match base_format {
        0x12 => swizzle1f("bitcast<f32>(w)"),
        0x13 => swizzle1f("abs(bitcast<f32>(w))"),
        0x18 => swizzle1f("max(f32(bitcast<i32>(w)) / 2147483647.0, -1.0)"),
        0x01 => swizzle1f(&format!("snorm8({h})")),
        0x0a => swizzle1f(&format!("snorm16({h})")),
        0x0b => swizzle1f(&format!("unpack2x16float({h}).x")),
        0x06 => {
            let signed5 = |sh: u32| format!("snorm5_lane(({h} >> {sh}u) & 0x1fu)");
            let lo = format!("f32({h} & 0x3fu) / 63.0");
            if selector == 1 {
                format!("vec4<f32>({}, {}, {lo}, 1.0)", signed5(11), signed5(6))
            } else {
                format!("vec4<f32>({lo}, {}, {}, 1.0)", signed5(6), signed5(11))
            }
        }
        0x08 => swizzle2f(
            &format!("snorm8({h} & 0xffu)"),
            &format!("snorm8({h} >> 8u)"),
        ),
        0x99 => {
            let byte = |i: u32| format!("snorm8({})", guest_byte(i));
            if selector == 1 {
                format!("vec4<f32>({}, {}, {}, 1.0)", byte(2), byte(1), byte(0))
            } else {
                format!("vec4<f32>({}, {}, {}, 1.0)", byte(0), byte(1), byte(2))
            }
        }
        0x0d => swizzle4f([
            "snorm8(w & 0xffu)".to_string(),
            "snorm8((w >> 8u) & 0xffu)".to_string(),
            "snorm8((w >> 16u) & 0xffu)".to_string(),
            "snorm8(w >> 24u)".to_string(),
        ]),
        0x10 => swizzle2f("snorm16(w & 0xffffu)", "snorm16(w >> 16u)"),
        0x11 => swizzle2f("unpack2x16float(w).x", "unpack2x16float(w).y"),
        0x19 => {
            let lane = |sh: u32| format!("f32((w >> {sh}u) & 0x1ffu) * se5_scale");
            if selector == 1 {
                format!("vec4<f32>({}, {}, {}, 1.0)", lane(18), lane(9), lane(0))
            } else {
                format!("vec4<f32>({}, {}, {}, 1.0)", lane(0), lane(9), lane(18))
            }
        }
        0x1a => {
            let lanes = [
                "small_float(w & 0x7ffu, 6u)",
                "small_float((w >> 11u) & 0x7ffu, 6u)",
                "small_float((w >> 22u) & 0x3ffu, 5u)",
            ];
            if selector == 1 {
                format!("vec4<f32>({}, {}, {}, 1.0)", lanes[2], lanes[1], lanes[0])
            } else {
                format!("vec4<f32>({}, {}, {}, 1.0)", lanes[0], lanes[1], lanes[2])
            }
        }
        0x9a => {
            let lane = |sh: u32| format!("small_float((w >> {sh}u) & 0x3ffu, 5u)");
            let alpha = "f32((w >> 30u) & 0x3u) / 3.0";
            if selector == 1 {
                format!(
                    "vec4<f32>({}, {}, {}, {alpha})",
                    lane(20),
                    lane(10),
                    lane(0)
                )
            } else {
                format!(
                    "vec4<f32>({}, {}, {}, {alpha})",
                    lane(0),
                    lane(10),
                    lane(20)
                )
            }
        }
        0x1b => swizzle4f([
            "unpack2x16float(w).x".to_string(),
            "unpack2x16float(w).y".to_string(),
            "unpack2x16float(w2).x".to_string(),
            "unpack2x16float(w2).y".to_string(),
        ]),
        0x1d => swizzle4f([
            "snorm16(w & 0xffffu)".to_string(),
            "snorm16(w >> 16u)".to_string(),
            "snorm16(w2 & 0xffffu)".to_string(),
            "snorm16(w2 >> 16u)".to_string(),
        ]),
        0x1e => swizzle2f("bitcast<f32>(w)", "bitcast<f32>(w2)"),
        _ => format!("vec4<f32>({byte_decode}) / 255.0"),
    };
    let returned = match &source {
        // The direct seed stands the decoded texel in
        // the attachment whole: the raw words as they
        // lie, the float lanes with the alpha fix the
        // contract seed spelled, the gamma bytes
        // decoded to linear, the plain bytes as they
        // stand.
        ConvertSource::Seed {
            colour: ColourKind::Raw64,
            ..
        } => "vec2<u32>(w, w2)".to_string(),
        ConvertSource::Seed {
            colour: ColourKind::Float16,
            alpha_fix: true,
            ..
        } => format!("vec4<f32>(seed_half({float_decode}).rgb, 1.0)"),
        ConvertSource::Seed {
            colour: ColourKind::Float16,
            ..
        } => format!("seed_half({float_decode})"),
        ConvertSource::Seed {
            colour: ColourKind::Srgb8,
            ..
        } => format!("seed_gamma({byte_decode})"),
        ConvertSource::Seed { .. } => format!("vec4<f32>({byte_decode}) / 255.0"),
        _ if float_output => float_decode,
        _ if base_format == 0x1e => {
            // The word-pair seam: the two float lanes whole
            // into the pair image, routed as declared.
            swizzle2f("bitcast<f32>(w)", "bitcast<f32>(w2)")
        }
        _ => format!("vec4<f32>({byte_decode}) / 255.0"),
    };
    // The guest words stand in `w` and `w2` whole:
    // loaded from the reconstructed raw rows, the
    // second word beside the first where the texel
    // crosses it, or gathered byte by byte from the
    // retained surfaces at their byte offsets.
    let (header, load) = match &source {
        ConvertSource::Raw => {
            let second = match base_format {
                0x1b..=0x1f => {
                    "let c2 = textureLoad(raw_src, vec2<i32>(i32(pos.x) * 2 + 1, i32(pos.y)), 0);\n\
                     \x20   let g2 = vec4<u32>(floor(c2 * 255.0 + 0.5));\n\
                     \x20   let w2 = g2.x | (g2.y << 8u) | (g2.z << 16u) | (g2.w << 24u);\n"
                }
                _ => "let w2 = 0u;\n",
            };
            let first = if matches!(base_format, 0x1b..=0x1f) {
                "vec2<i32>(i32(pos.x) * 2, i32(pos.y))".to_string()
            } else {
                raw_at.to_string()
            };
            (
                "@group(0) @binding(0) var raw_src: texture_2d<f32>;\n\
                 fn guest_byte(at: u32, y: i32) -> u32 {\n\
                 \x20   let c = textureLoad(raw_src, vec2<i32>(i32(at / 4u), y), 0);\n\
                 \x20   let g = vec4<u32>(floor(c * 255.0 + 0.5));\n\
                 \x20   let w = g.x | (g.y << 8u) | (g.z << 16u) | (g.w << 24u);\n\
                 \x20   return (w >> ((at % 4u) * 8u)) & 0xffu;\n\
                 }\n"
                    .to_string(),
                format!(
                    "let c = textureLoad(raw_src, {first}, 0);\n\
                     \x20   let g = vec4<u32>(floor(c * 255.0 + 0.5));\n\
                     \x20   let w = g.x | (g.y << 8u) | (g.z << 16u) | (g.w << 24u);\n\
                     \x20   {second}"
                ),
            )
        }
        ConvertSource::Scratch => {
            let word_x = match base_format {
                0x00 | 0x01 => "u32(pos.x) / 4u",
                0x02..=0x0b => "u32(pos.x) / 2u",
                0x1b..=0x1f => "u32(pos.x) * 2u",
                _ => "u32(pos.x)",
            };
            let second = if matches!(base_format, 0x1b..=0x1f) {
                "let w2 = scratch_rows[word_at + 1u];\n"
            } else {
                "let w2 = 0u;\n"
            };
            (
                "struct Push { word_width: u32 }\n\
                 @group(0) @binding(0) var<storage, read> scratch_rows: array<u32>;\n\
                 var<immediate> push: Push;\n\
                 fn guest_byte(at: u32, y: i32) -> u32 {\n\
                 \x20   let w = scratch_rows[u32(y) * push.word_width + at / 4u];\n\
                 \x20   return (w >> ((at % 4u) * 8u)) & 0xffu;\n\
                 }\n"
                    .to_string(),
                format!(
                    "let word_at = u32(pos.y) * push.word_width + {word_x};\n\
                     \x20   let w = scratch_rows[word_at];\n\
                     \x20   {second}"
                ),
            )
        }
        ConvertSource::Direct {
            sources,
            desc_bpp,
            aligned,
            row_aligned,
        } => {
            // One binding a source in record order, the
            // ten-bit table once where any source's
            // encode reads it, and the push words flat:
            // the descriptor pitch, then each source's
            // relative byte offset, pitch, tight row
            // and height whole - or, row-aligned, the
            // column and row its first descriptor texel
            // stands at beside its tight extent.
            let mut header = String::new();
            let mut push_fields = "row_bytes: u32".to_string();
            let mut ten_table = String::new();
            let mut encodes = Vec::new();
            for (at, (format, kind, _)) in sources.iter().enumerate() {
                let (texel_type, encode, table) = colour_encode_spelling(*format, *kind);
                header.push_str(&format!(
                    "@group(0) @binding({at}) var src{at}: {texel_type};\n"
                ));
                push_fields.push_str(&if *row_aligned {
                    format!(
                        ", s{at}_col: i32, s{at}_width: u32, s{at}_row: i32, s{at}_height: u32"
                    )
                } else {
                    format!(
                        ", s{at}_offset: i32, s{at}_pitch: u32, s{at}_tight: u32, s{at}_height: u32"
                    )
                });
                if ten_table.is_empty() {
                    ten_table = table;
                }
                encodes.push(encode);
            }
            header.push_str(&format!(
                "struct Push {{ {push_fields} }}\n\
                 var<immediate> push: Push;\n\
                 {ten_table}{COLOUR_ENCODE_HELPERS}"
            ));
            let load = if *aligned && !*row_aligned {
                // One texel a descriptor texel whole:
                // its first guest byte names the source
                // texel at the source pitch, and the
                // encode's guest word is the descriptor
                // texel's own.
                let guest_bpp = sources[0].2;
                format!(
                    "let byte_at = u32(push.s0_offset) + u32(pos.y) * push.row_bytes \
                     + u32(pos.x) * {desc_bpp}u;\n\
                     \x20   let texel = textureLoad(src0, vec2<i32>(\
                     i32((byte_at % push.s0_pitch) / {guest_bpp}u), \
                     i32(byte_at / push.s0_pitch)), 0);\n\
                     \x20   {}\n\
                     \x20   let w = guest.x;\n\
                     \x20   let w2 = guest.y;\n",
                    encodes[0]
                )
            } else if *row_aligned {
                // Every source walks the descriptor's
                // rows at its own pitch, so each word
                // names its source texel by column and
                // row whole: the last source whose tight
                // extent holds that column and row
                // answers, the grace's zero where none
                // does, and no word divides its guest
                // offset by a pitch to find its texel.
                let mut load = "var w = 0u;\n   var w2 = 0u;\n".to_string();
                for chunk in 0..desc_bpp / 4 {
                    load.push_str(
                        "   {\n   var gathered_word = 0u;\n   var word_done = false;\n",
                    );
                    for (at, (_, _, guest_bpp)) in sources.iter().enumerate().rev() {
                        let ratio = desc_bpp / guest_bpp;
                        let texel_at = chunk * 4 / guest_bpp;
                        let high = u32::from(chunk * 4 % guest_bpp >= 4);
                        load.push_str(&format!(
                            "   if !word_done {{\n\
                             \x20      let col = i32(pos.x) * {ratio} + {texel_at} + push.s{at}_col;\n\
                             \x20      let row = i32(pos.y) + push.s{at}_row;\n\
                             \x20      if col >= 0 && col < i32(push.s{at}_width) \
                             && row >= 0 && row < i32(push.s{at}_height) {{\n\
                             \x20         let texel = textureLoad(src{at}, vec2<i32>(col, row), 0);\n\
                             \x20         {}\n\
                             \x20         gathered_word = select(guest.x, guest.y, {high} == 1u);\n\
                             \x20         word_done = true;\n\
                             \x20      }}\n   }}\n",
                            encodes[at]
                        ));
                    }
                    load.push_str(&format!(
                        "   {} = gathered_word;\n   }}\n",
                        if chunk == 0 { "w" } else { "w2" }
                    ));
                }
                load
            } else {
                // Every descriptor word gathered whole
                // where its last writer holds it whole:
                // a four-byte word standing aligned in
                // one source texel of four or eight guest
                // bytes loads that texel once and takes
                // the word its encode spells, where the
                // byte gather loaded and encoded the same
                // texel four times a word. The last
                // source touching any byte of the word
                // decides, as the reconstruction painted
                // in record order: where it holds only
                // part of the word - a writer boundary, a
                // tight row's edge, pitch padding - or no
                // source touches it, every byte gathers
                // from its own last writer exactly as
                // before, the grace's zero included.
                // Narrower descriptor texels keep the
                // byte gather whole.
                let byte_gather = |byte: u32, target: &str| -> String {
                    let mut gather = "   {\n".to_string();
                    for at in 0..sources.len() {
                        gather.push_str(&format!(
                            "   let rel{at} = push.s{at}_offset + i32(u32(pos.y) \
                             * push.row_bytes + u32(pos.x) * {desc_bpp}u + {byte}u);\n"
                        ));
                    }
                    gather.push_str("   var gathered = 0u;\n");
                    for (at, (_, _, guest_bpp)) in sources.iter().enumerate().rev() {
                        gather.push_str(&format!(
                            "   {}if rel{at} >= 0 \
                             && u32(rel{at}) / push.s{at}_pitch < push.s{at}_height \
                             && u32(rel{at}) % push.s{at}_pitch < push.s{at}_tight {{\n\
                             \x20      let texel = textureLoad(src{at}, vec2<i32>(\
                             i32((u32(rel{at}) % push.s{at}_pitch) / {guest_bpp}u), \
                             i32(u32(rel{at}) / push.s{at}_pitch)), 0);\n\
                             \x20      {}\n\
                             \x20      let lane = u32(rel{at}) % {guest_bpp}u;\n\
                             \x20      gathered = (select(guest.x, guest.y, lane >= 4u) \
                             >> ((lane % 4u) * 8u)) & 0xffu;\n\
                             \x20   }}",
                            if at + 1 == sources.len() { "" } else { "else " },
                            encodes[at]
                        ));
                    }
                    gather.push_str(&format!(
                        "\n   {target} |= gathered << {}u;\n   }}\n",
                        (byte % 4) * 8
                    ));
                    gather
                };
                let word_gather =
                    desc_bpp.is_multiple_of(4) && sources.iter().any(|(_, _, guest_bpp)| guest_bpp.is_multiple_of(4));
                let mut load = "var w = 0u;\n   var w2 = 0u;\n".to_string();
                for chunk in 0..desc_bpp.div_ceil(4) {
                    let base_byte = chunk * 4;
                    let chunk_len = (desc_bpp - base_byte).min(4);
                    if !word_gather || chunk_len < 4 {
                        for byte in base_byte..base_byte + chunk_len {
                            load.push_str(&byte_gather(byte, if byte < 4 { "w" } else { "w2" }));
                        }
                        continue;
                    }
                    load.push_str(&format!(
                        "   {{\n   let base = i32(u32(pos.y) * push.row_bytes \
                         + u32(pos.x) * {desc_bpp}u + {base_byte}u);\n\
                         \x20   var gathered_word = 0u;\n\
                         \x20   var word_done = false;\n\
                         \x20   var decided = false;\n"
                    ));
                    for (at, (_, _, guest_bpp)) in sources.iter().enumerate().rev() {
                        load.push_str(&format!(
                            "   if !decided {{\n\
                             \x20      let rel = push.s{at}_offset + base;\n\
                             \x20      let row = select(0, rel / i32(push.s{at}_pitch), rel >= 0);\n\
                             \x20      let col = select(0, rel % i32(push.s{at}_pitch), rel >= 0);\n\
                             \x20      let touches = select(rel + 3 >= 0, \
                             row < i32(push.s{at}_height) && (col < i32(push.s{at}_tight) \
                             || (col + 3 >= i32(push.s{at}_pitch) \
                             && row + 1 < i32(push.s{at}_height))), rel >= 0);\n\
                             \x20      if touches {{\n\
                             \x20         decided = true;\n"
                        ));
                        if guest_bpp.is_multiple_of(4) {
                            load.push_str(&format!(
                                "         if rel >= 0 && (rel & 3) == 0 \
                                 && row < i32(push.s{at}_height) \
                                 && col + 4 <= i32(push.s{at}_tight) {{\n\
                                 \x20            let texel = textureLoad(src{at}, \
                                 vec2<i32>(col / {guest_bpp}, row), 0);\n\
                                 \x20            {}\n\
                                 \x20            gathered_word = select(guest.x, guest.y, \
                                 (col % {guest_bpp}) >= 4);\n\
                                 \x20            word_done = true;\n\
                                 \x20         }}\n",
                                encodes[at]
                            ));
                        }
                        load.push_str("      }\n   }\n");
                    }
                    load.push_str("   if !word_done {\n");
                    for byte in base_byte..base_byte + 4 {
                        load.push_str(&byte_gather(byte, "gathered_word"));
                    }
                    load.push_str(&format!(
                        "   }}\n   {} = gathered_word;\n   }}\n",
                        if base_byte < 4 { "w" } else { "w2" }
                    ));
                }
                load
            };
            (header, load)
        }
        ConvertSource::Seed {
            colour,
            samples,
            raw,
            ..
        } => {
            let (scale_x, scale_y) = grid_scale(*samples);
            let stored = if *raw {
                format!(
                    "vec2<u32>(frag_pos.xy) * vec2<u32>({scale_x}u, {scale_y}u) \
                     + vec2<u32>(sample % {scale_x}u, sample / {scale_x}u)"
                )
            } else {
                "vec2<u32>(frag_pos.xy)".to_string()
            };
            let word_x = match base_format {
                0x00 | 0x01 => "stored.x / 4u",
                0x02..=0x0b => "stored.x / 2u",
                0x1b..=0x1f | u32::MAX => "stored.x * 2u",
                _ => "stored.x",
            };
            let second = if matches!(base_format, 0x1b..=0x1f | u32::MAX) {
                "let w2 = seed_rows[word_at + 1u];\n"
            } else {
                "let w2 = 0u;\n"
            };
            // The gamma bytes decode through the exact
            // sRGB table, one entry a stored byte at
            // its true linear value, so no shader pow
            // approximation stands between the seed and
            // the attachment's own encode. The float
            // lanes quantise to the half picture they
            // stood in, so a blend over the seed reads
            // the stored texel whole, never the wider
            // decode a tile may hold between draws.
            let gamma = if *colour == ColourKind::Float16 {
                "fn seed_half_lane(v: f32) -> f32 {\n\
                 \x20   let inf = bitcast<f32>(0x7f800000u);\n\
                 \x20   return select(v, select(-inf, inf, v > 0.0), abs(v) >= 65520.0);\n\
                 }\n\
                 fn seed_half(v: vec4<f32>) -> vec4<f32> {\n\
                 \x20   let q = vec4<f32>(seed_half_lane(v.x), seed_half_lane(v.y), \
                 seed_half_lane(v.z), seed_half_lane(v.w));\n\
                 \x20   return vec4<f32>(unpack2x16float(pack2x16float(q.xy)), \
                 unpack2x16float(pack2x16float(q.zw)));\n\
                 }\n"
                    .to_string()
            } else if *colour == ColourKind::Srgb8 {
                let table = (0..=255u32)
                    .map(|byte| {
                        let encoded = f64::from(byte) / 255.0;
                        let linear = if encoded <= 0.04045 {
                            encoded / 12.92
                        } else {
                            ((encoded + 0.055) / 1.055).powf(2.4)
                        };
                        format!("{:?}", linear as f32)
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "const SRGB_DECODE: array<f32, 256> = array<f32, 256>({table});\n\
                     fn seed_gamma(b: vec4<u32>) -> vec4<f32> {{\n\
                     \x20   return vec4<f32>(SRGB_DECODE[b.x], SRGB_DECODE[b.y], \
                     SRGB_DECODE[b.z], f32(b.w) / 255.0);\n\
                     }}\n"
                )
            } else {
                String::new()
            };
            (
                format!(
                    "struct Push {{ word_width: u32 }}\n\
                     @group(0) @binding(0) var<storage, read> seed_rows: array<u32>;\n\
                     var<immediate> push: Push;\n\
                     fn guest_byte(at: u32, y: i32) -> u32 {{\n\
                     \x20   let w = seed_rows[u32(y) * push.word_width + at / 4u];\n\
                     \x20   return (w >> ((at % 4u) * 8u)) & 0xffu;\n\
                     }}\n\
                     {gamma}"
                ),
                format!(
                    "let stored = {stored};\n\
                     \x20   let pos = vec4<f32>(f32(stored.x), f32(stored.y), 0.0, 1.0);\n\
                     \x20   let word_at = stored.y * push.word_width + {word_x};\n\
                     \x20   let w = seed_rows[word_at];\n\
                     \x20   {second}"
                ),
            )
        }
    };
    let (fragment_param, out_ty) = match &source {
        ConvertSource::Seed { colour, raw, .. } => (
            if *raw {
                "@builtin(position) frag_pos: vec4<f32>, \
                 @builtin(sample_index) sample: u32"
            } else {
                "@builtin(position) frag_pos: vec4<f32>"
            },
            if *colour == ColourKind::Raw64 {
                "vec2<u32>"
            } else {
                "vec4<f32>"
            },
        ),
        _ => ("@builtin(position) pos: vec4<f32>", "vec4<f32>"),
    };
    format!(
        "{header}\
         {helpers}\
         fn snorm5_lane(v: u32) -> f32 {{\n\
         \x20   let s = select(f32(v), f32(v) - 32.0, v >= 16u);\n\
         \x20   return max(s / 15.0, -1.0);\n\
         }}\n\
         @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
         \x20   let corner = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n\
         \x20   return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);\n\
         }}\n\
         @fragment fn fs({fragment_param}) -> @location(0) {out_ty} {{\n\
         \x20   {load}\
         \x20   let se5_scale = bitcast<f32>(((w >> 27u) + 103u) << 23u);\n\
         \x20   return {returned};\n\
         }}\n"
    )
}

/// How a descriptor names a retained depth or stencil
/// plane exact: the plane it reads, its base format and
/// the selector routing its lanes. The spellings are
/// the ones a plane is sampled through: F32 and F32M
/// (0x12/0x13, one float lane), X8U24 (0x15, a stencil
/// byte over a 24-bit depth, its two routings alone),
/// and U16 (0x09, a 16-bit lane) over the depth plane,
/// and U8 (0x00) over a separate stencil plane. Any
/// other descriptor over a plane is a reinterpretation
/// no plane spelling serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthSpelling {
    pub stencil_plane: bool,
    pub base_format: u32,
    pub selector: u32,
}

impl DepthSpelling {
    /// Whether the conversion reads the depth aspect.
    pub fn needs_depth(self) -> bool {
        !self.stencil_plane
    }

    /// Whether the conversion reads the stencil aspect:
    /// a separate stencil plane, or the packed X8U24
    /// word whose stencil byte rides over its depth.
    pub fn needs_stencil(self) -> bool {
        self.stencil_plane || self.base_format == 0x15
    }

    /// Lanes the converted image stores: the packed
    /// X8U24 word's depth and stencil pair, one lane
    /// for every other spelling. The selector routing
    /// stands in the sampled view's component mapping,
    /// never in stored lanes, so no converted texel
    /// carries a routed copy or a constant.
    pub fn convert_lanes(self) -> u32 {
        if self.base_format == 0x15 { 2 } else { 1 }
    }

    /// Guest bytes one tight descriptor row names: the
    /// pitch floor an exact plane descriptor stands at
    /// or past, a wider pitch being the surface's own
    /// stride spelling whose padding the converted
    /// image replaces.
    pub fn tight_row_bytes(self, width: u32) -> Option<u32> {
        width.checked_mul(match self.base_format {
            0x00 => 1,
            0x09 => 2,
            _ => 4,
        })
    }
}

/// The plane spelling one descriptor declares, or
/// `None` where it names no plane exact. The selector
/// stands in the descriptor's selector bits, as the
/// capture carries it.
pub fn depth_spelling(base_format: u32, swizzle: u32) -> Option<DepthSpelling> {
    let selector = (swizzle >> 12) & 0x7;
    let stencil_plane = match base_format {
        0x12 | 0x13 | 0x09 => false,
        0x15 if selector <= 1 => false,
        0x00 => true,
        _ => return None,
    };
    Some(DepthSpelling {
        stencil_plane,
        base_format,
        selector,
    })
}

/// The conversion shader for one plane spelling: a
/// fullscreen triangle loading each texel of the
/// retained surface's depth and stencil aspects and
/// writing only the lanes the spelling stores - one
/// lane, or X8U24's depth and stencil pair in that
/// order - whole in float so linear filtering
/// interpolates the lane the guest named. The
/// selector routing stands in the sampled view's
/// component mapping, which filters each stored lane
/// once and routes it after, exact where the routed
/// copies and constants a four-lane image stored
/// filtered to themselves. The stored depth is
/// already the guest's window depth, so no re-encoding
/// stands between the attachment and the sample; the
/// packed spellings quantise to the bits their texel
/// holds, X8U24 to 24 and U16 to 16. A multisampled
/// source loads per sample: the stored grid's own
/// sample where the descriptor names it, sample zero
/// at the raster extent otherwise.
pub fn depth_convert_wgsl(spelling: DepthSpelling, samples: u32, expand: bool) -> String {
    let (out_ty, routing) = match (spelling.stencil_plane, spelling.base_format) {
        (true, _) => ("f32", "s"),
        // F32M's sign bit is a flag over the magnitude;
        // a stored depth is never negative, so the lane
        // is the value either way.
        (false, 0x12 | 0x13) => ("f32", "d"),
        (false, 0x09) => ("f32", "d16"),
        (false, _) => ("vec2<f32>", "vec2<f32>(d24, s)"),
    };
    let (scale_x, scale_y) = super::msaa::grid_scale(samples);
    let mut wgsl = String::new();
    if spelling.needs_depth() {
        wgsl.push_str(if samples > 1 {
            "@group(0) @binding(0) var depth_tex: texture_depth_multisampled_2d;\n"
        } else {
            "@group(0) @binding(0) var depth_tex: texture_depth_2d;\n"
        });
    }
    if spelling.needs_stencil() {
        let binding = u32::from(spelling.needs_depth());
        wgsl.push_str(&format!(
            "@group(0) @binding({binding}) var stencil_tex: {};\n",
            if samples > 1 {
                "texture_multisampled_2d<u32>"
            } else {
                "texture_2d<u32>"
            }
        ));
    }
    wgsl.push_str(&format!(
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
         \x20   let corner = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n\
         \x20   return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);\n\
         }}\n\
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) {out_ty} {{\n"
    ));
    if expand && samples > 1 {
        wgsl.push_str(&format!(
            "\x20   let grid = vec2<u32>(pos.xy);\n\
             \x20   let at = vec2<i32>(grid / vec2<u32>({scale_x}u, {scale_y}u));\n\
             \x20   let sample = (grid.y % {scale_y}u) * {scale_x}u + (grid.x % {scale_x}u);\n"
        ));
    } else {
        wgsl.push_str(
            "\x20   let at = vec2<i32>(pos.xy);\n\
             \x20   let sample = 0u;\n",
        );
    }
    if spelling.needs_depth() {
        wgsl.push_str("\x20   let d = textureLoad(depth_tex, at, sample);\n");
        if spelling.base_format == 0x15 {
            wgsl.push_str(
                "\x20   let d24 = round(clamp(d, 0.0, 1.0) * 16777215.0) / 16777215.0;\n",
            );
        }
        if spelling.base_format == 0x09 {
            wgsl.push_str("\x20   let d16 = round(clamp(d, 0.0, 1.0) * 65535.0) / 65535.0;\n");
        }
    }
    if spelling.needs_stencil() {
        wgsl.push_str("\x20   let s = f32(textureLoad(stencil_tex, at, sample).r) / 255.0;\n");
    }
    wgsl.push_str(&format!("\x20   return {routing};\n}}\n"));
    wgsl
}

/// One guest address mode as the sampler spells it.
/// Full-border clamp reads the border colour outside the
/// texture; ignore-border clamp is clamp-to-edge by name;
/// half-border clamp has no exact spelling, its outside
/// half border and half edge under linear filtering, so
/// it keeps clamp-to-edge and stays counted as silent
/// state. Past the guest's eight modes there is no
/// spelling and the descriptor refuses by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AddressMode {
    Repeat,
    MirroredRepeat,
    ClampToEdge,
    MirrorClampToEdge,
    ClampToBorder,
}

const ADDRESS_TABLE: [AddressMode; 8] = [
    AddressMode::Repeat,
    AddressMode::MirroredRepeat,
    AddressMode::ClampToEdge,
    AddressMode::MirrorClampToEdge,
    AddressMode::Repeat,
    AddressMode::ClampToBorder,
    AddressMode::ClampToEdge,
    AddressMode::ClampToEdge,
];

/// Bytes one plane-patch thread walks: a segment
/// split into bounded entries at word boundaries, as
/// the colour patch spells its segments, so the entry
/// list a gameplay plane stands a chunk at a
/// time instead of a word at a time - the host spelling
/// and the entry buffer shrink by the chunk whole,
/// and the dispatch stands thousands of threads wide
/// instead of one thread walking a plane serially.
pub const PLANE_PATCH_CHUNK: usize = 64;

/// The bounded patch entries `segments` spell whole:
/// one entry a [`PLANE_PATCH_CHUNK`] of a segment,
/// cut at a destination word boundary where the
/// segment runs on, so no two entries of one segment
/// share a word. The count the entry bytes reserve
/// exact beside it.
pub fn plane_patch_entry_count(segments: &[(usize, usize, usize)]) -> usize {
    segments
        .iter()
        .map(|&(dst, _, len)| {
            let mut count = 0;
            let mut at = 0;
            while at < len {
                count += 1;
                at += plane_patch_take(dst + at, len - at);
            }
            count
        })
        .sum()
}

/// The bytes one entry starting at destination byte
/// `dst` takes of the `left` segment bytes standing:
/// the chunk whole, cut back to a word boundary
/// where the segment runs past it.
fn plane_patch_take(dst: usize, left: usize) -> usize {
    let take = PLANE_PATCH_CHUNK.min(left);
    if take == left {
        return take;
    }
    take - (dst + take) % 4
}

/// Spell one injection's segments into bounded chunk
/// entries whole in `bytes`, reserved exact at
/// `plane_patch_entry_count` entries: destination
/// byte, source byte, the writer's row width in
/// samples, and packed beside them the chunk length
/// and the sample size, so the shader walks the
/// chunk word for word and recovers each byte from
/// its own sample exactly as the per-word entries
/// spelled it. Answers whether every destination
/// word stands once, in rising order: only then may
/// the shader write the scratch plain, no two
/// threads racing one word. Where a word could stand
/// twice the masked atomic pair stands as before, a
/// word at a time.
pub fn spell_plane_patch_entries(
    segments: &[(usize, usize, usize)],
    sample_bytes: usize,
    writer_width: u32,
    bytes: &mut Vec<u8>,
) -> bool {
    let mut unique = true;
    let mut last_word: Option<usize> = None;
    for &(dst, src, len) in segments {
        let mut at = 0;
        while at < len {
            let take = plane_patch_take(dst + at, len - at);
            let first_word = (dst + at) / 4;
            let word = (dst + at + take - 1) / 4;
            if last_word.is_some_and(|last| first_word <= last) {
                unique = false;
            }
            last_word = Some(word);
            for value in [
                (dst + at) as u32,
                (src + at) as u32,
                writer_width,
                take as u32 | ((sample_bytes as u32) << 8),
            ] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            at += take;
        }
    }
    unique
}

/// The patch shader injecting one plane's guest bytes
/// over a mixed descriptor's reconstructed rows: one
/// thread a bounded chunk of a segment, walking its
/// destination words and encoding each lane's sample
/// word as the guest form spells it - D16 and S8D24 quantised
/// with `floor(x + 0.5)`, the round-half-away the
/// guest decode spells where WGSL `round` takes ties
/// to even, DF32 the window depth's own bits, a stored
/// depth never negative so the mask bit reads clear -
/// and landing the word whole: a plain store where
/// the entries prove each word stands once, the
/// masked atomic pair where they do not. Each thread
/// recovers its entry from its dispatch row and the
/// grid's own width, so a grid stood inside the
/// device's workgroup count limits names every entry
/// once however many rows it carries. The scratch
/// stands at binding 0, the chunk entries at 1, the
/// depth plane at 2 where the word reads it and the
/// stencil plane at 3 where it reads that.
pub fn plane_patch_wgsl(
    guest_format: u32,
    stencil: bool,
    unique_words: bool,
    samples: u32,
) -> String {
    let needs_depth = !stencil;
    let needs_stencil = stencil || guest_format == 0x0126_6000;
    let scratch = if unique_words {
        "array<u32>"
    } else {
        "array<atomic<u32>>"
    };
    let mut wgsl = format!(
        "@group(0) @binding(0) var<storage, read_write> scratch: {scratch};\n\
         @group(0) @binding(1) var<storage, read> entries: array<vec4<u32>>;\n"
    );
    // A multisampled writer's grid sample loads from
    // the retained image at its raster texel and
    // sample index, the grid coordinate the entry
    // spells splitting into both; a single-sample
    // writer's texel loads whole as before.
    let (scale_x, scale_y) = super::msaa::grid_scale(samples);
    if needs_depth {
        wgsl.push_str(if samples > 1 {
            "@group(0) @binding(2) var depth_tex: texture_depth_multisampled_2d;\n"
        } else {
            "@group(0) @binding(2) var depth_tex: texture_depth_2d;\n"
        });
    }
    if needs_stencil {
        wgsl.push_str(if samples > 1 {
            "@group(0) @binding(3) var stencil_tex: texture_multisampled_2d<u32>;\n"
        } else {
            "@group(0) @binding(3) var stencil_tex: texture_2d<u32>;\n"
        });
    }
    let word = if stencil {
        "textureLoad(stencil_tex, texel_at, sample_index).r".to_string()
    } else {
        match guest_format {
            // D16: a 16-bit integer depth.
            0x0244_4000 => "u32(floor(clamp(d, 0.0, 1.0) * 65535.0 + 0.5))".to_string(),
            // S8D24: the stencil byte over a 24-bit depth.
            0x0126_6000 => "(textureLoad(stencil_tex, texel_at, sample_index).r << 24u) \
                 | u32(floor(clamp(d, 0.0, 1.0) * 16777215.0 + 0.5))"
                .to_string(),
            // DF32 and DF32M, with or without a separate
            // stencil plane: the f32 window depth's bits.
            _ => "bitcast<u32>(d)".to_string(),
        }
    };
    let depth_load = if needs_depth {
        "let d = textureLoad(depth_tex, texel_at, sample_index);\n"
    } else {
        ""
    };
    let land = if unique_words {
        "if (mask == 0xffffffffu) { scratch[word_at] = value; } \
         else { scratch[word_at] = (scratch[word_at] & ~mask) | value; }"
    } else {
        "atomicAnd(&scratch[word_at], ~mask);\
         atomicOr(&scratch[word_at], value);"
    };
    wgsl.push_str(&format!(
        "@compute @workgroup_size(64) fn cs(\
             @builtin(global_invocation_id) id: vec3<u32>, \
             @builtin(num_workgroups) groups: vec3<u32>) {{\
             let entry_at = id.y * (groups.x << 6u) + id.x;\
             if (entry_at >= arrayLength(&entries)) {{ return; }}\
             let entry = entries[entry_at];\
             let len = entry.w & 0xffu;\
             let sample_bytes = (entry.w >> 8u) & 7u;\
             var last_sample = 0xffffffffu;\
             var guest = 0u;\
             var at = 0u;\
             loop {{\
                 if (at >= len) {{ break; }}\
                 let byte = entry.x + at;\
                 let first = byte & 3u;\
                 let take = min(4u - first, len - at);\
                 var value = 0u;\
                 var mask = 0u;\
                 for (var lane = 0u; lane < take; lane++) {{\
                     let src = entry.y + at + lane;\
                     let sample = src / sample_bytes;\
                     if (sample != last_sample) {{\
                         last_sample = sample;\
                         let grid = vec2<u32>(sample % entry.z, sample / entry.z);\
                         let texel_at = vec2<i32>(grid / vec2<u32>({scale_x}u, {scale_y}u));\
                         let sample_index = (grid.y % {scale_y}u) * {scale_x}u + (grid.x % {scale_x}u);\
                         {depth_load}\
                         guest = {word};\
                     }}\
                     let byte_value = (guest >> ((src % sample_bytes) * 8u)) & 0xffu;\
                     value |= byte_value << ((first + lane) * 8u);\
                     mask |= 0xffu << ((first + lane) * 8u);\
                 }}\
                 let word_at = byte >> 2u;\
                 {land}\
                 at += take;\
             }}\
         }}\n"
    ));
    wgsl
}

/// The patch shader painting one retained colour
/// surface's guest bytes over a seed picture's tight
/// rows in the scratch: one thread a bounded
/// chunk of a byte segment -
/// destination byte, source byte in the surface's
/// tight rows, length, and the source tight row's
/// bytes - walking the segment texel for texel, so a
/// texel-unaligned composition seeds byte-shifted
/// exactly as guest memory lies and an overlay past
/// the crop cap spells whole as segments instead of
/// rectangles. The surface reads through its plain
/// view once a texel, each lane's byte recovered
/// whole from the normalised value, and the bytes
/// one destination word takes land under one masked
/// atomic pair, a whole word under one store, so
/// bytes of one word written by neighbouring threads
/// land whole beside each other. Each thread recovers
/// its entry from its dispatch row and the grid's own
/// width, as the plane patch spells it. The scratch
/// stands at binding 0, the segment entries at 1 and
/// the surface at 2.
/// Bytes one colour-patch thread walks: a whole
/// surface's segment split into bounded entries, so
/// the dispatch stands thousands of threads wide
/// instead of one thread walking megabytes serially.
pub const BYTE_PATCH_CHUNK: usize = 64;

/// The bounded patch entries `segments` spell whole:
/// one entry a `BYTE_PATCH_CHUNK` of a segment, the
/// count the entry bytes reserve exact beside it.
pub fn byte_patch_entry_count(segments: &[(usize, usize, usize)]) -> usize {
    segments
        .iter()
        .map(|&(_, _, len)| len.div_ceil(BYTE_PATCH_CHUNK))
        .sum()
}

/// Spell byte segments into bounded patch entries
/// whole in `bytes`, which the caller reserved exact
/// at `byte_patch_entry_count` entries: destination
/// byte, source byte, length at most
/// `BYTE_PATCH_CHUNK`, and the source tight row's
/// bytes, covering every segment byte exactly once
/// in guest order, no entry list standing beside the
/// bytes the host buffer takes.
pub fn spell_byte_patch_entries(
    segments: &[(usize, usize, usize)],
    src_row: u32,
    bytes: &mut Vec<u8>,
) {
    for &(dst, src, len) in segments {
        let mut at = 0;
        while at < len {
            let take = BYTE_PATCH_CHUNK.min(len - at);
            for word in [
                (dst + at) as u32,
                (src + at) as u32,
                take as u32,
                src_row,
            ] {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
            at += take;
        }
    }
}

/// The ten-bit small-float word nearest each byte,
/// judged once on the host: the shader table spells
/// what a 1024-word search a lane a byte found.
fn ten_bit_nearest_table() -> [u32; 256] {
    let lane = |word: u32| -> f32 {
        let exp = word >> 5;
        let frac = word & 0x1f;
        if exp == 0 {
            frac as f32 * (-19.0f32).exp2()
        } else {
            f32::from_bits(((exp + 112) << 23) | (frac << 18))
        }
    };
    let mut table = [0u32; 256];
    for (byte, slot) in table.iter_mut().enumerate() {
        let mut best_err = u32::MAX;
        for word in 0..1024u32 {
            let decoded =
                (lane(word).clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u32;
            let err = decoded.abs_diff(byte as u32);
            if err < best_err {
                best_err = err;
                *slot = word;
            }
        }
    }
    table
}

/// How one retained colour texel encodes into its
/// guest words: the sampled type its attachment
/// stands as, the spelling reading `texel` whole and
/// naming `guest` - `guest.x` the first four guest
/// bytes little-endian, `guest.y` the next four
/// where the texel is eight bytes - and the ten-bit
/// table where the encode reads it. The colour patch
/// paints those bytes into its scratch and the direct
/// conversion decodes them in place; both spell the
/// encode here whole, once.
fn colour_encode_spelling(
    format: u32,
    kind: ColourKind,
) -> (&'static str, String, String) {
    let base = format & 0xf180_0000;
    let sel = (format >> 20) & 3;
    let (texel_type, encode) = match kind {
        ColourKind::Raw64 => (
            "texture_2d<u32>",
            "let guest = vec2<u32>(texel.x, texel.y);".to_string(),
        ),
        ColourKind::Float16 => {
            // The attachment halves whole: pack each pair
            // back to its bits, so the encode reads the
            // lanes the surface stored, never a widened
            // rounding of them.
            let halves = "let h0 = pack2x16float(texel.xy);\n\
                          \x20           let h1 = pack2x16float(texel.zw);\n\
                          \x20           let hr = h0 & 0xffffu;\n\
                          \x20           let hg = h0 >> 16u;\n\
                          \x20           let hb = h1 & 0xffffu;\n\
                          \x20           let ha = h1 >> 16u;\n";
            let word = match base {
                0xf000_0000 => "hr".to_string(),
                0x0080_0000 => "h0".to_string(),
                0x1080_0000 => "bitcast<u32>(texel.x)".to_string(),
                0x2100_0000 => {
                    let (l0, l1, l2) = if sel == 1 {
                        ("hb", "hg", "hr")
                    } else {
                        ("hr", "hg", "hb")
                    };
                    format!(
                        "unsigned_float({l0}, 6u) | (unsigned_float({l1}, 6u) << 11u) \
                         | (unsigned_float({l2}, 5u) << 22u)"
                    )
                }
                0x3100_0000 => {
                    let lanes = if sel == 1 { "hb, hg, hr" } else { "hr, hg, hb" };
                    format!("halves_to_se5({lanes})")
                }
                0x4100_0000 => {
                    let (hi, mid, lo) = if sel == 1 {
                        ("hr", "hg", "hb")
                    } else {
                        ("hb", "hg", "hr")
                    };
                    format!(
                        "(unorm2(ha) << 30u) | (unsigned_float({hi}, 5u) << 20u) \
                         | (unsigned_float({mid}, 5u) << 10u) | unsigned_float({lo}, 5u)"
                    )
                }
                _ => "0u".to_string(),
            };
            (
                "texture_2d<f32>",
                format!("{halves}            let guest = vec2<u32>({word}, 0u);"),
            )
        }
        ColourKind::Unorm8 | ColourKind::Srgb8 => {
            let bytes = "let rgba = vec4<u32>(floor(texel * 255.0 + 0.5));\n\
                         \x20           let r = rgba.x;\n\
                         \x20           let g = rgba.y;\n\
                         \x20           let b = rgba.z;\n\
                         \x20           let a = rgba.w;\n";
            let swizzle4 = |lanes: [&str; 4]| {
                let routed = match sel {
                    1 => [2, 1, 0, 3],
                    2 => [3, 2, 1, 0],
                    3 => [1, 2, 3, 0],
                    _ => [0, 1, 2, 3],
                };
                // Memory order is the inverse routing of
                // the decode's lanes.
                let mut memory = [""; 4];
                for (at, lane) in routed.iter().enumerate() {
                    memory[*lane] = lanes[at];
                }
                format!(
                    "{} | ({} << 8u) | ({} << 16u) | ({} << 24u)",
                    memory[0], memory[1], memory[2], memory[3]
                )
            };
            let word = match base {
                0x0000_0000 | 0xd080_0000 | 0xe080_0000 => swizzle4(["r", "g", "b", "a"]),
                0x1000_0000 => {
                    if sel == 1 {
                        "b | (g << 8u) | (r << 16u)".to_string()
                    } else {
                        "r | (g << 8u) | (b << 16u)".to_string()
                    }
                }
                0x3000_0000 => {
                    let (hi, lo) = if sel == 0 { ("b", "r") } else { ("r", "b") };
                    format!(
                        "(quantise({hi}, 31u) << 11u) | (quantise(g, 63u) << 5u) | quantise({lo}, 31u)"
                    )
                }
                0x4000_0000 => {
                    let (hi, mid, lo) = if sel == 1 {
                        ("r", "g", "b")
                    } else {
                        ("b", "g", "r")
                    };
                    format!(
                        "(quantise(a, 1u) << 15u) | (quantise({hi}, 31u) << 10u) \
                         | (quantise({mid}, 31u) << 5u) | quantise({lo}, 31u)"
                    )
                }
                0x5000_0000 => {
                    let lanes = match sel {
                        1 => ["b", "g", "r", "a"],
                        2 => ["a", "b", "g", "r"],
                        3 => ["a", "r", "g", "b"],
                        _ => ["r", "g", "b", "a"],
                    };
                    format!(
                        "quantise({}, 15u) | (quantise({}, 15u) << 4u) \
                         | (quantise({}, 15u) << 8u) | (quantise({}, 15u) << 12u)",
                        lanes[0], lanes[1], lanes[2], lanes[3]
                    )
                }
                0x6000_0000 => {
                    let lanes = match sel {
                        1 => ["b", "g", "r", "a"],
                        2 => ["a", "b", "g", "r"],
                        3 => ["a", "r", "g", "b"],
                        _ => ["r", "g", "b", "a"],
                    };
                    format!(
                        "({} << 8u) | (quantise({}, 7u) << 5u) \
                         | (quantise({}, 7u) << 2u) | quantise({}, 3u)",
                        lanes[3], lanes[2], lanes[1], lanes[0]
                    )
                }
                0xf000_0000 => "half_of_byte(r)".to_string(),
                0x0080_0000 => "half_of_byte(r) | (half_of_byte(g) << 16u)".to_string(),
                0x1080_0000 => "bitcast<u32>(f32(r) / 255.0)".to_string(),
                0x2080_0000 => "snorm_lane(r, 32767u)".to_string(),
                0x3080_0000 => "snorm_lane(r, 32767u) | (snorm_lane(g, 32767u) << 16u)".to_string(),
                0x4080_0000 => "(r * 257u)".to_string(),
                0x5080_0000 => "(r * 257u) | ((g * 257u) << 16u)".to_string(),
                0x6080_0000 => {
                    let (hi, mid, lo) = if sel == 1 {
                        ("r", "g", "b")
                    } else {
                        ("b", "g", "r")
                    };
                    format!(
                        "(quantise(a, 3u) << 30u) | (quantise({hi}, 1023u) << 20u) \
                         | (quantise({mid}, 1023u) << 10u) | quantise({lo}, 1023u)"
                    )
                }
                0x8080_0000 | 0x9080_0000 => "r".to_string(),
                0xa080_0000 => {
                    let (hi, lo) = if sel == 1 { ("r", "b") } else { ("b", "r") };
                    format!("(signed5({hi}) << 11u) | (signed5(g) << 6u) | quantise({lo}, 63u)")
                }
                0xb080_0000 => "r | (g << 8u)".to_string(),
                0xc080_0000 => "snorm_lane(r, 127u) | (snorm_lane(g, 127u) << 8u)".to_string(),
                0x2100_0000 => {
                    let (l0, l1, l2) = if sel == 1 {
                        ("b", "g", "r")
                    } else {
                        ("r", "g", "b")
                    };
                    format!(
                        "unsigned_float(half_of_byte({l0}), 6u) \
                         | (unsigned_float(half_of_byte({l1}), 6u) << 11u) \
                         | (unsigned_float(half_of_byte({l2}), 5u) << 22u)"
                    )
                }
                0x3100_0000 => {
                    let lanes = if sel == 1 { "b, g, r" } else { "r, g, b" };
                    format!("bytes_to_se5({lanes})")
                }
                0x4100_0000 => {
                    let (hi, mid, lo) = if sel == 1 {
                        ("r", "g", "b")
                    } else {
                        ("b", "g", "r")
                    };
                    format!(
                        "(quantise(a, 3u) << 30u) | (ten_bit_nearest({hi}) << 20u) \
                         | (ten_bit_nearest({mid}) << 10u) | ten_bit_nearest({lo})"
                    )
                }
                _ => "r | (g << 8u) | (b << 16u) | (a << 24u)".to_string(),
            };
            (
                "texture_2d<f32>",
                format!("{bytes}            let guest = vec2<u32>({word}, 0u);"),
            )
        }
    };
    // The ten-bit table stands only where the encode
    // reads it, so other formats keep their words.
    let ten_table = if base == 0x4100_0000
        && matches!(kind, ColourKind::Unorm8 | ColourKind::Srgb8)
    {
        let words = ten_bit_nearest_table()
            .iter()
            .map(|word| format!("{word}u"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "const TEN_BIT_NEAREST: array<u32, 256> = \
             array<u32, 256>({words});\nfn ten_bit_nearest(c: u32) -> u32 \
             {{ return TEN_BIT_NEAREST[c]; }}\n"
        )
    } else {
        String::new()
    };
    (texel_type, encode, ten_table)
}

/// The lane helpers the colour encode spells whole,
/// shared by every shader encoding a retained texel.
const COLOUR_ENCODE_HELPERS: &str = "\
fn quantise(c: u32, max: u32) -> u32 { return (c * max + 127u) / 255u; }\n\
         fn snorm_lane(c: u32, max: u32) -> u32 { return (c * max + 127u) / 255u; }\n\
         fn signed5(c: u32) -> u32 {\n\
         \x20   let s = i32(floor((f32(c) / 255.0 * 2.0 - 1.0) * 15.0 + 0.5));\n\
         \x20   return u32(clamp(s, -15, 15)) & 0x1fu;\n\
         }\n\
         fn half_of_byte(c: u32) -> u32 {\n\
         \x20   return pack2x16float(vec2<f32>(f32(c) / 255.0, 0.0)) & 0xffffu;\n\
         }\n\
         fn lane_keep(h: u32) -> u32 {\n\
         \x20   return select(0u, 0xffffffffu, h <= 0x7c00u);\n\
         }\n\
         fn unsigned_float(h: u32, mant: u32) -> u32 {\n\
         \x20   let max_finite = (30u << mant) | ((1u << mant) - 1u);\n\
         \x20   let rounded = (h + (1u << (9u - mant))) >> (10u - mant);\n\
         \x20   return min(rounded, max_finite) & lane_keep(h);\n\
         }\n\
         fn unorm2(h: u32) -> u32 {\n\
         \x20   let lanes = u32(h >= 0x3156u) + u32(h >= 0x3800u) + u32(h >= 0x3aabu);\n\
         \x20   return lanes & lane_keep(h);\n\
         }\n\
         fn se5_mantissa(h: u32, exp: u32) -> u32 {\n\
         \x20   if h == 0u { return 0u; }\n\
         \x20   let e = h >> 10u;\n\
         \x20   var sig = h & 0x3ffu;\n\
         \x20   var shift = i32(exp);\n\
         \x20   if e != 0u {\n\
         \x20       sig = 1024u + sig;\n\
         \x20       shift = i32(exp) + 1 - i32(e);\n\
         \x20   }\n\
         \x20   if shift < 0 { return sig << u32(-shift); }\n\
         \x20   if shift >= 12 { return 0u; }\n\
         \x20   if shift == 0 { return sig; }\n\
         \x20   return (sig + (1u << u32(shift - 1))) >> u32(shift);\n\
         }\n\
         fn halves_to_se5(l0: u32, l1: u32, l2: u32) -> u32 {\n\
         \x20   if l0 == 0x7c00u || l1 == 0x7c00u || l2 == 0x7c00u {\n\
         \x20       return (31u << 27u) | (0x1ffu << 18u) | (0x1ffu << 9u) | 0x1ffu;\n\
         \x20   }\n\
         \x20   let c0 = select(0u, l0, l0 < 0x7c00u);\n\
         \x20   let c1 = select(0u, l1, l1 < 0x7c00u);\n\
         \x20   let c2 = select(0u, l2, l2 < 0x7c00u);\n\
         \x20   let top = max(c0, max(c1, c2));\n\
         \x20   if top == 0u { return 0u; }\n\
         \x20   let top_exp = top >> 10u;\n\
         \x20   var exp = top_exp + 1u;\n\
         \x20   if top_exp == 0u {\n\
         \x20       exp = (31u - firstLeadingBit(top)) - 8u;\n\
         \x20   }\n\
         \x20   if se5_mantissa(top, exp) > 0x1ffu {\n\
         \x20       if exp == 31u {\n\
         \x20           return (31u << 27u) | (0x1ffu << 18u) | (0x1ffu << 9u) | 0x1ffu;\n\
         \x20       }\n\
         \x20       exp += 1u;\n\
         \x20   }\n\
         \x20   return (exp << 27u) | (se5_mantissa(c2, exp) << 18u) \
         | (se5_mantissa(c1, exp) << 9u) | se5_mantissa(c0, exp);\n\
         }\n\
         fn bytes_to_se5(l0: u32, l1: u32, l2: u32) -> u32 {\n\
         \x20   let top = max(l0, max(l1, l2));\n\
         \x20   if top == 0u { return 0u; }\n\
         \x20   var exp = (31u - firstLeadingBit(top)) + 8u;\n\
         \x20   if ((top << (24u - exp)) + 127u) / 255u > 0x1ffu { exp += 1u; }\n\
         \x20   let m0 = ((l0 << (24u - exp)) + 127u) / 255u;\n\
         \x20   let m1 = ((l1 << (24u - exp)) + 127u) / 255u;\n\
         \x20   let m2 = ((l2 << (24u - exp)) + 127u) / 255u;\n\
         \x20   return (exp << 27u) | (m2 << 18u) | (m1 << 9u) | m0;\n\
         }\n\
         ";

pub fn colour_patch_wgsl(format: u32, kind: ColourKind) -> String {
    let base = format & 0xf180_0000;
    let guest_bpp = match base {
        0x8080_0000 | 0x9080_0000 => 1,
        0x3000_0000 | 0x4000_0000 | 0x5000_0000 | 0x6000_0000 | 0xf000_0000 | 0x2080_0000
        | 0x4080_0000 | 0xa080_0000 | 0xb080_0000 | 0xc080_0000 => 2,
        0x1000_0000 => 3,
        0x0100_0000 | 0x1100_0000 => 8,
        _ => 4,
    };
    let (texel_type, encode, ten_table) = colour_encode_spelling(format, kind);
    format!(
        "{ten_table}\
         @group(0) @binding(0) var<storage, read_write> scratch: array<atomic<u32>>;\n\
         @group(0) @binding(1) var<storage, read> entries: array<vec4<u32>>;\n\
         @group(0) @binding(2) var colour_tex: {texel_type};\n\
         {COLOUR_ENCODE_HELPERS}\
         @compute @workgroup_size(64) fn cs(\n\
         \x20   @builtin(global_invocation_id) id: vec3<u32>,\n\
         \x20   @builtin(num_workgroups) groups: vec3<u32>) {{\n\
         \x20   let entry_at = id.y * (groups.x << 6u) + id.x;\n\
         \x20   if (entry_at >= arrayLength(&entries)) {{ return; }}\n\
         \x20   let entry = entries[entry_at];\n\
         \x20   var at = 0u;\n\
         \x20   while (at < entry.z) {{\n\
         \x20       let src = entry.y + at;\n\
         \x20       let lane0 = src % {guest_bpp}u;\n\
         \x20       let texel = textureLoad(colour_tex,\n\
         \x20           vec2<i32>(i32((src % entry.w) / {guest_bpp}u), i32(src / entry.w)), 0);\n\
         \x20       {encode}\n\
         \x20       var run_word = 0u;\n\
         \x20       var run_mask = 0u;\n\
         \x20       var run_value = 0u;\n\
         \x20       for (var lane = lane0; lane < {guest_bpp}u; lane += 1u) {{\n\
         \x20           let offset = at + (lane - lane0);\n\
         \x20           if (offset >= entry.z) {{ break; }}\n\
         \x20           let word = select(guest.x, guest.y, lane >= 4u);\n\
         \x20           let byte = (word >> ((lane & 3u) * 8u)) & 0xffu;\n\
         \x20           let dst = entry.x + offset;\n\
         \x20           let shift = (dst & 3u) * 8u;\n\
         \x20           if (run_mask != 0u && (dst >> 2u) != run_word) {{\n\
         \x20               if (run_mask == 0xffffffffu) {{\n\
         \x20                   atomicStore(&scratch[run_word], run_value);\n\
         \x20               }} else {{\n\
         \x20                   atomicAnd(&scratch[run_word], ~run_mask);\n\
         \x20                   atomicOr(&scratch[run_word], run_value);\n\
         \x20               }}\n\
         \x20               run_mask = 0u;\n\
         \x20               run_value = 0u;\n\
         \x20           }}\n\
         \x20           run_word = dst >> 2u;\n\
         \x20           run_mask = run_mask | (0xffu << shift);\n\
         \x20           run_value = run_value | (byte << shift);\n\
         \x20       }}\n\
         \x20       if (run_mask == 0xffffffffu) {{\n\
         \x20           atomicStore(&scratch[run_word], run_value);\n\
         \x20       }} else if (run_mask != 0u) {{\n\
         \x20           atomicAnd(&scratch[run_word], ~run_mask);\n\
         \x20           atomicOr(&scratch[run_word], run_value);\n\
         \x20       }}\n\
         \x20       at += {guest_bpp}u - lane0;\n\
         \x20   }}\n\
         }}\n"
    )
}

/// The staging ring's cap: past it a scene refuses whole
/// by name instead of growing the host allocation without
/// bound, the geometry ring's budget spelled for textures.
pub const STAGING_CAP: u64 = 512 * 1024 * 1024;

/// The sampler spelling of one guest address mode, or
/// `None` past the guest's eight.
pub fn address_mode(mode: u32) -> Option<AddressMode> {
    ADDRESS_TABLE.get(mode as usize).copied()
}

/// The diagnostic arms the mip verdicts read, as plain
/// values the caller judges from its knobs once:
/// whether guest-authored levels are selected over
/// generated ones, and whether generated chains are on
/// at all. Both stand on in the shipped spelling; each
/// off arm is the diagnostic that restores the older
/// picture whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MipKnobs {
    pub guest_levels: bool,
    pub generated: bool,
}

impl Default for MipKnobs {
    fn default() -> Self {
        Self {
            guest_levels: true,
            generated: true,
        }
    }
}

/// One bound guest texture as its descriptor states it:
/// extent, faces, the seam its texels decoded onto, the
/// gamma and filter asks, the declared levels and the
/// guest chain the snapshot held, by count and byte
/// length alone so judging never forces the decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub width: u32,
    pub height: u32,
    pub faces: u32,
    pub seam: TexelSeam,
    pub gamma: bool,
    pub base_format: u32,
    pub min_filter_linear: bool,
    pub mag_filter_linear: bool,
    pub addr_mode_u: u32,
    pub addr_mode_v: u32,
    pub lod_min: u32,
    pub levels: u32,
    pub mip_filter: u32,
    /// Bytes per guest row, 0 where unknown: the pitch
    /// the claim pricing walks.
    pub row_bytes: u32,
    /// Whether a raw payload names every level linear:
    /// `Some(true)` where its levels all stand linear,
    /// `Some(false)` where one stands swizzled, `None`
    /// where no raw payload names the layout at all.
    pub raw_linear: Option<bool>,
    pub guest_bytes_unwritten: bool,
    /// The guest's own chain below level 0, `(levels,
    /// decoded bytes)` counting level 0 in the levels, or
    /// `None` where the snapshot held level 0 alone.
    pub guest_mips: Option<(u32, usize)>,
}

/// The guest bytes one descriptor names whole, priced
/// as the proven claim prices them: a range understated
/// samples stale guest bytes, and one overstated
/// refuses a texture that merely sits near a surface.
/// The block geometry is the guest format's own: a
/// compressed texture's row pitch is per block row, so
/// pricing it per texel row claimed several times the
/// bytes it occupies and refused by false overlap, and
/// a declared chain prices every level it names, face
/// by face, where pricing level 0 alone let a writer
/// over the chain's tail stand unclaimed. A level
/// prices at its Morton-padded block grid only where
/// its layout can be the swizzled one: a raw payload
/// naming swizzled levels, a cube face, an unknown
/// pitch, or a pitch at least the padded stride. A
/// pitch under the padded stride cannot spell a
/// swizzled surface, so that texture is linear and
/// prices at its pitched rows. A format no block table
/// sizes prices at its pitched rows whole.
pub fn guest_span(descriptor: &Descriptor) -> u64 {
    let Some((block_w, block_h, block_bytes)) = block_geometry(descriptor.base_format) else {
        let row = u64::from(descriptor.row_bytes)
            .max(u64::from(descriptor.width) * descriptor.seam.bytes_per_texel() as u64);
        return row
            .saturating_mul(u64::from(descriptor.height.max(1)))
            .saturating_mul(u64::from(descriptor.faces.max(1)));
    };
    let linear = descriptor.faces <= 1
        && match descriptor.raw_linear {
            Some(linear) => linear,
            None => {
                descriptor.row_bytes != 0
                    && u64::from(descriptor.row_bytes)
                        < u64::from(descriptor.width)
                            .div_ceil(u64::from(block_w))
                            .next_power_of_two()
                            .saturating_mul(u64::from(block_bytes))
            }
        };
    let mut face = 0u64;
    for level in 0..descriptor.levels.clamp(1, 16) {
        let w = u64::from((descriptor.width >> level).max(1));
        let h = u64::from((descriptor.height >> level).max(1));
        let blocks_x = w.div_ceil(u64::from(block_w));
        let blocks_y = h.div_ceil(u64::from(block_h));
        let morton = blocks_x
            .next_power_of_two()
            .saturating_mul(blocks_y.next_power_of_two())
            .saturating_mul(u64::from(block_bytes));
        // The pitched form: level 0's own pitch where
        // the descriptor names one, tight block rows
        // below it, a pitch under the tight row floored
        // at the tight row.
        let pitched = if level == 0 && descriptor.row_bytes != 0 {
            let tight = if block_w == 1 {
                w.div_ceil(8) * 8 * u64::from(block_bytes)
            } else {
                blocks_x * u64::from(block_bytes)
            };
            u64::from(descriptor.row_bytes).max(tight)
        } else if block_w == 1 {
            w.div_ceil(8) * 8 * u64::from(block_bytes)
        } else {
            blocks_x * u64::from(block_bytes)
        }
        .saturating_mul(blocks_y);
        // YUV420's chroma planes follow the luma plane.
        let planes = if matches!(descriptor.base_format, 0x90 | 0x91) {
            pitched / 2
        } else {
            0
        };
        let level_bytes = if linear { pitched } else { morton.max(pitched) };
        face = face.saturating_add(level_bytes.saturating_add(planes));
    }
    face.saturating_mul(u64::from(descriptor.faces.max(1)))
}

/// `(block width, block height, bytes per block)` for
/// one guest base format, as the guest layout spells
/// it. `None` for a format it cannot size.
fn block_geometry(base_format: u32) -> Option<(u32, u32, u32)> {
    Some(match base_format {
        0x00 | 0x01 | 0x95 => (1, 1, 1),
        0x94 => (2, 1, 1),
        0x02..=0x0b => (1, 1, 2),
        0x98 | 0x99 => (1, 1, 3),
        0x9a => (1, 1, 4),
        0x0c..=0x1a => (1, 1, 4),
        0x1b..=0x1f => (1, 1, 8),
        0x80 | 0x82 => (8, 4, 8),
        0x81 | 0x83 => (4, 4, 8),
        0x84 | 0x85 | 0x88 | 0x89 => (4, 4, 8),
        0x86 | 0x87 | 0x8a | 0x8b => (4, 4, 16),
        0x90 | 0x91 => (1, 1, 1),
        0x92 => (1, 1, 2),
        _ => return None,
    })
}

/// The device limits the descriptor judgement reads, as
/// plain values from the limit query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureLimits {
    pub max_dimension_2d: u32,
    pub max_dimension_cube: u32,
    pub max_array_layers: u32,
}

/// What retained state claims about this descriptor,
/// judged by the retained slice and read here in the
/// proven order: a retained surface overlaps the
/// unwritten guest bytes, the texture is its own target's
/// surface, and an earlier substitution already served
/// the claim, which stands both refusals down.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Claims {
    pub keep_earlier: bool,
    pub retained_claim: bool,
    pub own_surface: bool,
}

/// The upload shape of one bound texture: the format its
/// seam spells, the layers and levels its image takes,
/// and the decoded byte count that shape expects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub format: UploadFormat,
    /// Image array layers: six for a cube, one otherwise.
    pub layers: u32,
    /// Faces the decoded source actually carries: one
    /// for a flat texture replicated onto a cube
    /// sampler's faces, six for a cube on a 2D sampler
    /// whose face 0 alone binds.
    pub faces: u32,
    pub cube: bool,
    pub levels: u32,
    /// Decoded bytes a texel, the source's own width
    /// even where staging respells it narrower.
    pub bytes_per_texel: usize,
    pub expected_bytes: usize,
    /// The decoded RG32F lanes respell as half float on
    /// upload; set by the mip judgement, which alone
    /// knows the device.
    pub half_convert: bool,
}

impl Shape {
    /// Bytes a texel occupies in staging: four under the
    /// half respelling, the decoded width otherwise. That
    /// is also the image's texel width in every spelling.
    pub fn staging_bytes_per_texel(&self) -> usize {
        if self.half_convert {
            4
        } else {
            self.bytes_per_texel
        }
    }

    /// Faces staging builds once: every cube face, the
    /// one flat face a cube sampler replicates, or face 0
    /// of a cube on a 2D sampler.
    pub fn built_faces(&self) -> u32 {
        if self.cube { self.faces } else { 1 }
    }
}

/// Whether this descriptor's seam and declaration take a
/// generated chain candidate at all: the byte seam where
/// generated chains are on and the guest declared levels
/// for it (or the diagnostic arm restores the invented
/// chain whole), a float seam where the guest declared
/// levels the device may generate. A video frame never:
/// drawn once at 1:1, its chain is a third more upload
/// nobody reads.
fn chain_candidate(descriptor: &Descriptor, knobs: MipKnobs) -> bool {
    // The YUV base formats, as the platform names them.
    let video = matches!(descriptor.base_format, 0x90..=0x92);
    let byte_chain = !video
        && descriptor.seam == TexelSeam::Rgba8
        && knobs.generated
        && (descriptor.levels > 1 || !knobs.guest_levels);
    let float_chain =
        descriptor.levels > 1 && descriptor.seam != TexelSeam::Rgba8 && knobs.generated;
    byte_chain || float_chain
}

/// The most levels a generated chain for this descriptor
/// may hold: the guest's declared count, because the
/// device never samples past it, so a partial chain grown
/// to 1x1 filters minified surfaces the hardware reads
/// sharper. A one-level texture reaches a chain only
/// through the diagnostic arm, which restores the
/// invented full chain whole, so it stays uncapped.
fn chain_cap(descriptor: &Descriptor) -> u32 {
    if descriptor.levels > 1 {
        descriptor.levels
    } else {
        u32::MAX
    }
}

/// Levels in the whole chain an extent spells, halving
/// to 1x1.
pub fn full_chain_levels(width: u32, height: u32) -> u32 {
    32 - width.max(height).max(1).leading_zeros()
}

/// The chain level count the descriptor's shape carries
/// before the device verdicts: the declared stop where a
/// chain is a candidate, one level where none is. The
/// sampler's max LOD and the lod-min clamp both read
/// this count, so they inherit the stop.
pub fn chain_levels(descriptor: &Descriptor, knobs: MipKnobs) -> u32 {
    if chain_candidate(descriptor, knobs) {
        full_chain_levels(descriptor.width, descriptor.height).min(chain_cap(descriptor))
    } else {
        1
    }
}

/// Judge one bound texture's descriptor whole, once, in
/// the proven order. A cube sampler takes the six square
/// faces the guest captured, or replicates one flat
/// square face into all six rather than refusing the
/// scene whole; a 2D sampler takes face 0 of a cube. An
/// extent or face count the sampler cannot name, a
/// retained claim on unwritten bytes no substitution
/// served, and the texture's own surface refuse as
/// `Texture`; an address mode past the guest's eight
/// refuses as `SamplerState`, after all three.
pub fn judge_descriptor(
    descriptor: &Descriptor,
    cube_sampler: bool,
    limits: TextureLimits,
    claims: Claims,
    knobs: MipKnobs,
) -> Result<Shape, Refusal> {
    let cube = match (cube_sampler, descriptor.faces) {
        (true, 6 | 1) => true,
        (false, 1 | 6) => false,
        _ => {
            return Err(refuse(
                IneligibleReason::Texture,
                u64::from(descriptor.faces),
            ));
        }
    };
    if descriptor.width == 0 || descriptor.height == 0 {
        return Err(refuse(
            IneligibleReason::Texture,
            u64::from(descriptor.width.max(descriptor.height)),
        ));
    }
    if cube {
        if descriptor.width != descriptor.height
            || descriptor.width > limits.max_dimension_cube
            || limits.max_array_layers < 6
        {
            return Err(refuse(
                IneligibleReason::Texture,
                u64::from(descriptor.width),
            ));
        }
    } else if descriptor.width > limits.max_dimension_2d
        || descriptor.height > limits.max_dimension_2d
    {
        return Err(refuse(
            IneligibleReason::Texture,
            u64::from(descriptor.width.max(descriptor.height)),
        ));
    }
    let bytes_per_texel = descriptor.seam.bytes_per_texel();
    let expected_bytes = (descriptor.width as usize)
        .checked_mul(descriptor.height as usize)
        .and_then(|texels| texels.checked_mul(bytes_per_texel))
        .and_then(|face| face.checked_mul(descriptor.faces as usize))
        .ok_or_else(|| refuse(IneligibleReason::Texture, u64::from(descriptor.width)))?;
    if !claims.keep_earlier && descriptor.guest_bytes_unwritten && claims.retained_claim {
        // A retained surface claims these unwritten bytes
        // and no substitution served it: uploading the
        // snapshot would bind stale guest bytes over
        // pixels only the GPU holds.
        return Err(refuse(IneligibleReason::Texture, 0));
    }
    if !claims.keep_earlier && claims.own_surface {
        return Err(refuse(IneligibleReason::Texture, 0));
    }
    if address_mode(descriptor.addr_mode_u).is_none()
        || address_mode(descriptor.addr_mode_v).is_none()
    {
        return Err(refuse(
            IneligibleReason::SamplerState,
            u64::from(descriptor.addr_mode_u.max(descriptor.addr_mode_v)),
        ));
    }
    Ok(Shape {
        format: upload_format(descriptor.seam, descriptor.gamma),
        layers: if cube { 6 } else { 1 },
        faces: descriptor.faces,
        cube,
        levels: chain_levels(descriptor, knobs),
        bytes_per_texel,
        expected_bytes,
        half_convert: false,
    })
}

/// Whether the guest filter asks for linear sampling at
/// `levels`: magnification and minification always can,
/// mip filtering only across a chain the sampler may
/// actually reach.
pub fn filter_linear(descriptor: &Descriptor, levels: u32) -> bool {
    descriptor.min_filter_linear
        || descriptor.mag_filter_linear
        || (descriptor.mip_filter != 0 && levels > 1)
}

/// What one format's optimal tiling carries on this
/// device, as plain values from the format query.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FormatFeatures {
    pub sampled: bool,
    pub colour_attachment: bool,
    pub transfer_src: bool,
    pub transfer_dst: bool,
    pub filter_linear: bool,
    pub blit_src: bool,
    pub blit_dst: bool,
}

impl FormatFeatures {
    /// Whether the format carries an uploaded sampled
    /// image, filtering linearly when asked.
    pub fn usable(self, linear: bool) -> bool {
        self.sampled && self.transfer_dst && (!linear || self.filter_linear)
    }

    /// Whether a mip chain generates on the GPU in this
    /// format: every level blits linearly down from the
    /// one below, so the format must be a blit source and
    /// destination and filter linearly, and the image
    /// carrying the chain transfers both ways beside
    /// the blit. The blit filters in the format's own
    /// space: sRGB levels average in linear light,
    /// float levels in float.
    pub fn generates_mips(self) -> bool {
        self.blit_src
            && self.blit_dst
            && self.filter_linear
            && self.transfer_src
            && self.transfer_dst
    }
}

/// The uses one owned texture image stands created
/// with, named whole so the format gate judges
/// exactly the image recording creates, neither
/// narrower nor wider: a conversion destination
/// attaches where it samples and transfers only
/// beside a chain, a patch or a generated chain
/// transfers back out where a plain upload only
/// receives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageUse {
    pub sampled: bool,
    pub colour_attachment: bool,
    pub transfer_src: bool,
    pub transfer_dst: bool,
}

impl ImageUse {
    /// Whether the format carries every use named,
    /// filtering linearly where the served ask still
    /// stands.
    pub fn carries(self, features: FormatFeatures, linear: bool) -> bool {
        (!self.sampled || features.sampled)
            && (!self.colour_attachment || features.colour_attachment)
            && (!self.transfer_src || features.transfer_src)
            && (!self.transfer_dst || features.transfer_dst)
            && (!linear || features.filter_linear)
    }
}

/// The uses one owned texture image stands created
/// with, from the spelling that fills it: a
/// conversion renders level 0 into the image it
/// samples from, a chain below it receiving the
/// guest's levels or blitting down; every other
/// spelling receives its texels, crops or clear by
/// transfer, and a patch crossing its scratch or a
/// generated chain blitting down reads it back out.
pub fn owned_image_use(
    convert: bool,
    levels: u32,
    patch: bool,
    generate_mips: bool,
) -> ImageUse {
    if convert {
        ImageUse {
            sampled: true,
            colour_attachment: true,
            transfer_src: levels > 1,
            transfer_dst: levels > 1,
        }
    } else {
        ImageUse {
            sampled: true,
            colour_attachment: false,
            transfer_src: patch || generate_mips,
            transfer_dst: true,
        }
    }
}

/// The upload spelling of an RG32F texture, and whether
/// its lanes convert to half float on the way: the exact
/// lanes wherever the guest points or the device filters
/// them linearly, the half lanes only where a linear ask
/// meets a device that cannot filter the 32-bit lanes
/// but can sample, receive and filter the half lanes.
/// Where neither filters, the exact spelling stands and
/// the sampler downgrades to nearest.
pub fn rg32_spelling(
    linear_ask: bool,
    features: impl Fn(UploadFormat) -> FormatFeatures,
) -> (UploadFormat, bool) {
    if linear_ask
        && !features(UploadFormat::Rg32Float).filter_linear
        && features(UploadFormat::Rg16Float).usable(true)
    {
        (UploadFormat::Rg16Float, true)
    } else {
        (UploadFormat::Rg32Float, false)
    }
}

/// Decoded bytes of the guest levels below level 0 for
/// one shape, layer-major over `faces`.
pub fn guest_mip_bytes(
    width: u32,
    height: u32,
    levels: u32,
    bytes_per_texel: usize,
    faces: u32,
) -> usize {
    (1..levels)
        .map(|level| {
            (width >> level).max(1) as usize * (height >> level).max(1) as usize * bytes_per_texel
        })
        .sum::<usize>()
        * faces as usize
}

/// Whether the guest's own chain is the selected chain:
/// the knob selects it, and the held count and byte
/// length match the shape whole. Judged without reading
/// the lazy decode, so a cache hit never forces it.
pub fn guest_chain_selected(
    knobs: MipKnobs,
    levels: u32,
    held: Option<(u32, usize)>,
    want_bytes: usize,
) -> bool {
    knobs.guest_levels
        && levels > 1
        && held.is_some_and(|(held_levels, bytes)| held_levels == levels && bytes == want_bytes)
}

/// The mip verdicts for one shape: whether the guest's
/// own chain uploads as written, and whether the chain
/// generates on the GPU from level 0. Neither, at more
/// than one level, is the CPU chain the byte seam builds
/// into staging.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MipVerdict {
    pub guest_chain: bool,
    pub generate: bool,
}

impl MipVerdict {
    /// Whether staging builds the chain on the CPU: a
    /// chain the guest did not author and the device
    /// does not generate, which only the byte seam
    /// reaches, the float seams having kept one level.
    pub fn cpu_chain(self, levels: u32) -> bool {
        levels > 1 && !self.guest_chain && !self.generate
    }
}

/// Judge the mip chain and the RG32F respelling for
/// `shape` against the device, respelling and
/// downgrading the shape in place where the format or
/// the device cannot carry the chain as declared.
/// Judged before the identity and cache keys name the
/// level count, so a downgraded binding keys as the
/// one-level image it uploads. `image_fits` answers
/// whether the format's image properties carry the
/// shape's extent, layers and levels, told whether
/// generation would also read the image back as a blit
/// source.
pub fn judge_mips(
    descriptor: &Descriptor,
    shape: &mut Shape,
    knobs: MipKnobs,
    features: impl Fn(UploadFormat) -> FormatFeatures,
    image_fits: impl Fn(&Shape, bool) -> bool,
) -> MipVerdict {
    // An RG32F binding respells as half float where its
    // linear ask needs it, the ask judged at the declared
    // levels: a mip-linear ask over a chain the half
    // lanes can generate and filter takes them, where the
    // exact lanes would keep one level and step. The
    // format keys the dedup and the retained cache, so a
    // point binding of the same texels keeps its own
    // exact image beside the half one.
    if descriptor.seam == TexelSeam::Rg32Float {
        (shape.format, shape.half_convert) =
            rg32_spelling(filter_linear(descriptor, shape.levels), &features);
    }
    // The guest's own levels, where the snapshot held the
    // whole declared chain, upload as written: generating
    // over them samples a chain the guest never authored.
    let guest_chain = guest_chain_selected(
        knobs,
        shape.levels,
        descriptor.guest_mips,
        guest_mip_bytes(
            descriptor.width,
            descriptor.height,
            shape.levels,
            shape.bytes_per_texel,
            shape.faces,
        ),
    );
    // A chain the guest did not author generates on the
    // GPU where the device blits it. A float chain exists
    // only that way or as the guest's own, so where
    // neither holds, or the format's image answer cannot
    // carry the chain, the float image keeps the one
    // level it always had instead of refusing a scene
    // that drew before the declaration was honoured. The
    // byte seam keeps its CPU chain where the blit is
    // missing.
    let mut generate = shape.levels > 1 && !guest_chain && features(shape.format).generates_mips();
    if shape.levels > 1 && descriptor.seam != TexelSeam::Rgba8 {
        let fits = (generate || guest_chain) && image_fits(shape, generate);
        if !fits {
            shape.levels = 1;
            generate = false;
            // A half respelling the mip ask alone forced
            // buys nothing once the chain is gone: the
            // exact lanes stand again, rather than point
            // sampling narrower ones.
            if shape.half_convert && !filter_linear(descriptor, 1) {
                shape.format = UploadFormat::Rg32Float;
                shape.half_convert = false;
            }
        }
    }
    MipVerdict {
        guest_chain,
        generate,
    }
}

/// Judge the shape's format against the device: every
/// use the owned image stands created with carried
/// whole, as the linear ask requires, and its image
/// answer carrying the shape's extent, layers and
/// levels at that same usage, refusing whole as
/// `Texture` where either fails, here rather than at
/// upload. `linear` is the guest ask already judged
/// against the format's filtering, so a format that
/// cannot filter linearly has downgraded the sampler
/// to nearest and asks nothing it cannot do.
pub fn judge_format(
    linear: bool,
    features: FormatFeatures,
    image_use: ImageUse,
    image_fits: bool,
) -> Result<(), Refusal> {
    if !image_use.carries(features, linear) || !image_fits {
        return Err(refuse(IneligibleReason::Texture, 0));
    }
    Ok(())
}

/// The anisotropy ceiling a device offers: its limit
/// where the feature stands, floored at the single
/// sample every sampler may spell, and that floor alone
/// where the feature is absent whatever the limit field
/// carries.
pub fn anisotropy_ceiling(supported: bool, limit: f32) -> f32 {
    if supported { limit.max(1.0) } else { 1.0 }
}

/// The anisotropy cap one scene plans at: the Settings
/// ask clamped to the device ceiling, whole samples
/// only, so a ceiling between levels takes the level
/// below it and never a level the device did not
/// promise.
pub fn anisotropy_cap(settings: u32, ceiling: f32) -> u32 {
    (settings as f32).min(ceiling) as u32
}

/// Effective sampler LOD clamp: the sampler requires
/// min LOD at or below max LOD, so a guest `lod_min`
/// past the chain's last level, or past the guest's own
/// four-bit field, clamps to it.
pub fn effective_lod_min(lod_min: u32, levels: u32) -> u32 {
    lod_min.min(15).min(levels.saturating_sub(1))
}

/// One sampler state, exactly as created: the filters
/// the guest ask survived as, the address spellings, the
/// LOD clamps inside the chain, and the anisotropy. The
/// border colour is transparent black and the W mode
/// repeats, in every spelling, so neither is state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerState {
    pub min_linear: bool,
    pub mag_linear: bool,
    pub mip_linear: bool,
    pub addr_u: AddressMode,
    pub addr_v: AddressMode,
    pub lod_min: u32,
    /// The chain's last level, as the sampler's max LOD
    /// bits: the chain stops at the guest's declaration,
    /// and the sampler inherits the stop.
    pub max_lod_bits: u32,
    pub anisotropy: u32,
}

/// Spell the sampler for one bound texture: linear where
/// the guest asked and the planned format filters
/// linearly on this device, nearest otherwise, never a
/// refusal, so a wide-float surface samples on a device
/// with no linear float filtering. Mirror clamp spells
/// its exact mode only where creation enabled the
/// feature or its extension; elsewhere it degrades to
/// mirrored repeat, exact beside the edge and never an
/// invalid sampler. Anisotropy takes the Settings cap
/// only where minification survived linear through
/// the mips: it is a minification footprint
/// technique, so a nearest magnification leg never
/// participates and does not withhold it, while nearest
/// minification or a disabled mip filter is the guest's
/// own ask and stays exact. The descriptor judgement
/// has already refused an unspellable address mode.
pub fn judge_sampler(
    descriptor: &Descriptor,
    levels: u32,
    linear_supported: bool,
    anisotropy_cap: u32,
    mirror_clamp_supported: bool,
) -> SamplerState {
    let nearest = !linear_supported;
    let address = |mode: u32| match address_mode(mode).expect("descriptor judged") {
        AddressMode::MirrorClampToEdge if !mirror_clamp_supported => {
            AddressMode::MirroredRepeat
        }
        mode => mode,
    };
    let anisotropy_eligible =
        descriptor.min_filter_linear && descriptor.mip_filter != 0 && !nearest;
    SamplerState {
        min_linear: descriptor.min_filter_linear && !nearest,
        mag_linear: descriptor.mag_filter_linear && !nearest,
        mip_linear: descriptor.mip_filter != 0 && !nearest,
        addr_u: address(descriptor.addr_mode_u),
        addr_v: address(descriptor.addr_mode_v),
        lod_min: effective_lod_min(descriptor.lod_min, levels),
        max_lod_bits: (levels.saturating_sub(1) as f32).to_bits(),
        anisotropy: if anisotropy_eligible {
            anisotropy_cap
        } else {
            1
        },
    }
}

/// The frame slot's texture staging ring, as
/// bookkeeping: a head, a cap, and the placements and
/// refusals it has judged. It rewinds whole, only after
/// its slot's fence; the caller owns the bytes and
/// writes each placement in place. Alignment padding
/// before a piece is logical only: no copy names it, so
/// nothing writes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagingRing {
    head: u64,
    capacity: u64,
    placements: u64,
    refused: u64,
    pad: u64,
}

impl Default for StagingRing {
    fn default() -> Self {
        Self::new(STAGING_CAP)
    }
}

impl StagingRing {
    pub fn new(capacity: u64) -> Self {
        Self {
            head: 0,
            capacity,
            placements: 0,
            refused: 0,
            pad: 0,
        }
    }

    pub fn head(&self) -> u64 {
        self.head
    }

    pub fn placements(&self) -> u64 {
        self.placements
    }

    pub fn refused(&self) -> u64 {
        self.refused
    }

    pub fn pad(&self) -> u64 {
        self.pad
    }

    /// Place one staging piece of `len` bytes at
    /// `align`, answering its offset. Judged whole
    /// before the head moves: a piece past the cap
    /// refuses by name and leaves the ring as it stood.
    pub fn place(&mut self, len: usize, align: usize) -> Result<u64, Refusal> {
        let align = (align.max(1)) as u64;
        let offset = self.head.checked_next_multiple_of(align);
        let end = offset.and_then(|offset| offset.checked_add(len as u64));
        match (offset, end) {
            (Some(offset), Some(end)) if end <= self.capacity => {
                self.pad += offset - self.head;
                self.head = end;
                self.placements += 1;
                Ok(offset)
            }
            _ => {
                self.refused += 1;
                Err(refuse(IneligibleReason::ResourceLimit, len as u64))
            }
        }
    }

    /// Rewind the ring whole. The caller calls this only
    /// after the owning slot's fence completed; rewinding
    /// earlier would recycle staging the GPU may still
    /// copy from.
    pub fn rewind(&mut self) {
        self.head = 0;
    }
}

/// One staging-to-image copy of a planned upload: one
/// mip level of one array layer, at its staging offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copy {
    pub offset: u64,
    pub width: u32,
    pub height: u32,
    pub level: u32,
    pub layer: u32,
}

/// What one staging piece carries, so the writer fills
/// every byte from its named source and nothing else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceSource {
    /// One built face's level 0, copied from the decode,
    /// converted lane for lane where the shape respells.
    Level0 { face: u32 },
    /// One built face's guest-authored level, copied
    /// from the guest chain, converted likewise.
    GuestLevel { face: u32, level: u32 },
    /// Every built face's whole chain, built on the CPU
    /// layer-major in one piece.
    CpuChain,
}

/// One placed staging piece: where it lands, how long
/// it stands, and what fills it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub offset: u64,
    pub len: usize,
    pub source: PieceSource,
}

/// One texture upload as judged: the staging pieces in
/// placement order, the copies recording spells, and
/// one face's chain bytes, which the retained cache
/// accounts whole over every layer however staging
/// carried it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UploadPlan {
    pub pieces: Vec<Piece>,
    pub copies: Vec<Copy>,
    pub chain_bytes: usize,
}

/// Extent of one mip level, halving with a floor of one.
fn level_extent(width: u32, height: u32, level: u32) -> (u32, u32) {
    ((width >> level).max(1), (height >> level).max(1))
}

/// One face's chain bytes at the staging texel width,
/// the whole chain however it is produced.
fn chain_bytes(descriptor: &Descriptor, shape: &Shape) -> usize {
    (0..shape.levels)
        .map(|level| {
            let (w, h) = level_extent(descriptor.width, descriptor.height, level);
            w as usize * h as usize * shape.staging_bytes_per_texel()
        })
        .sum()
}

/// Judge one texture miss's upload whole against the
/// staging ring: the guest chain level for level per
/// built face where the guest authored it, the CPU
/// chain in one piece where nobody did and the device
/// does not generate, level 0 alone per built face
/// otherwise, generation included. Every layer's copy
/// reads its face's one staging, a replicated flat face
/// included. `guest_texels_len` is the held guest
/// chain's decoded length where one stands, judged
/// against its declaration before anything places: a
/// short chain refuses whole, the ring as it stood.
/// Past the ring's cap the upload refuses by name; a
/// piece already placed stands, as the proven staging
/// leaves it, and the scene refuses whole either way.
pub fn plan_upload(
    ring: &mut StagingRing,
    descriptor: &Descriptor,
    shape: &Shape,
    verdict: MipVerdict,
    guest_texels_len: Option<usize>,
) -> Result<UploadPlan, Refusal> {
    let built_faces = shape.built_faces();
    let staging_bpt = shape.staging_bytes_per_texel();
    let face_bytes = shape.expected_bytes / shape.faces as usize;
    let mut pieces = Vec::new();
    let mut copies = Vec::with_capacity((shape.levels * shape.layers) as usize);
    if verdict.guest_chain && shape.levels > 1 {
        let declared = descriptor.guest_mips.map(|(_, bytes)| bytes);
        if guest_texels_len != declared {
            return Err(refuse(
                IneligibleReason::Texture,
                guest_texels_len.unwrap_or(0) as u64,
            ));
        }
        // Level 0 from the decode, the rest from the
        // guest chain, each piece at the staging texel
        // alignment, converted where the half respelling
        // asks.
        let mut offsets = Vec::with_capacity((built_faces * shape.levels) as usize);
        for face in 0..built_faces {
            for level in 0..shape.levels {
                let (w, h) = level_extent(descriptor.width, descriptor.height, level);
                let decoded = w as usize * h as usize * shape.bytes_per_texel;
                let len = decoded / shape.bytes_per_texel * staging_bpt;
                let offset = ring.place(len, staging_bpt)?;
                pieces.push(Piece {
                    offset,
                    len,
                    source: if level == 0 {
                        PieceSource::Level0 { face }
                    } else {
                        PieceSource::GuestLevel { face, level }
                    },
                });
                offsets.push(offset);
            }
        }
        for layer in 0..shape.layers {
            let face = (layer % shape.faces) as usize;
            for level in 0..shape.levels {
                let (w, h) = level_extent(descriptor.width, descriptor.height, level);
                copies.push(Copy {
                    offset: offsets[face * shape.levels as usize + level as usize],
                    width: w,
                    height: h,
                    level,
                    layer,
                });
            }
        }
    } else if verdict.cpu_chain(shape.levels) {
        debug_assert_eq!(
            descriptor.seam,
            TexelSeam::Rgba8,
            "float seams keep one level"
        );
        // The chain builds straight into staging at the
        // alignment its first level's copy would have
        // taken: every level is a whole number of texels,
        // so the levels sit back to back at the same
        // offsets separate pieces would have taken, and
        // the budget refuses at the same size.
        // Layer-major: every level of one face, then the
        // next face.
        let face_chain = chain_bytes(descriptor, shape);
        let offset = ring.place(face_chain * built_faces as usize, shape.bytes_per_texel)?;
        pieces.push(Piece {
            offset,
            len: face_chain * built_faces as usize,
            source: PieceSource::CpuChain,
        });
        for layer in 0..shape.layers {
            let mut cursor = offset + (layer % shape.faces) as u64 * face_chain as u64;
            for level in 0..shape.levels {
                let (w, h) = level_extent(descriptor.width, descriptor.height, level);
                copies.push(Copy {
                    offset: cursor,
                    width: w,
                    height: h,
                    level,
                    layer,
                });
                cursor += w as u64 * h as u64 * shape.bytes_per_texel as u64;
            }
        }
    } else {
        // Level 0 alone, staged per built face: a
        // replicated flat face stages once and every
        // layer's copy reads that staging. A plain copy
        // aligns at the decoded texel width, a converted
        // piece at the staging width it writes.
        let staging_face = face_bytes / shape.bytes_per_texel * staging_bpt;
        let align = if shape.half_convert {
            staging_bpt
        } else {
            shape.bytes_per_texel
        };
        let mut offsets = Vec::with_capacity(built_faces as usize);
        for face in 0..built_faces {
            let offset = ring.place(staging_face, align)?;
            pieces.push(Piece {
                offset,
                len: staging_face,
                source: PieceSource::Level0 { face },
            });
            offsets.push(offset);
        }
        for layer in 0..shape.layers {
            copies.push(Copy {
                offset: offsets[(layer % shape.faces) as usize],
                width: descriptor.width,
                height: descriptor.height,
                level: 0,
                layer,
            });
        }
    }
    Ok(UploadPlan {
        pieces,
        copies,
        chain_bytes: chain_bytes(descriptor, shape),
    })
}

/// One f32 lane as IEEE half bits, round-to-nearest
/// even, overflow and NaN saturating to infinity: the
/// respelling's own conversion, spelled here so the
/// staging bytes are this file's to answer for.
fn f32_to_half(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let mut mant = (x & 0x007f_ffff) as i32;
    let exp = ((x >> 23) & 0xff) as i32 - 127 + 15;
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        mant |= 0x0080_0000;
        let shift = 14 - exp;
        let half = (mant >> shift) as u16;
        let rem = mant & ((1 << shift) - 1);
        let tie = 1 << (shift - 1);
        let round = u16::from(rem > tie || (rem == tie && half & 1 == 1));
        return sign | (half + round);
    }
    let half = ((exp as u16) << 10) | ((mant >> 13) as u16);
    let rem = mant & 0x1fff;
    let round = u16::from(rem > 0x1000 || (rem == 0x1000 && (mant >> 13) & 1 == 1));
    sign | (half + round)
}

/// Convert decoded RG32F lanes into half-float staging
/// bytes, lane for lane: `dst` is half `src`'s length,
/// every byte written whole.
pub fn rg32_to_half_into(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len() * 2, src.len());
    for (dst, src) in dst.chunks_exact_mut(2).zip(src.chunks_exact(4)) {
        let lane = f32::from_le_bytes(src.try_into().expect("four bytes"));
        dst.copy_from_slice(&f32_to_half(lane).to_le_bytes());
    }
}

/// Write one upload plan's pieces into the staging bytes
/// at their offsets, every byte whole: level 0 and guest
/// levels copied from their decode, converted lane for
/// lane where the shape respells, the CPU chain built
/// in place. Padding between pieces is no copy's and
/// stays as it stood.
pub fn stage_into(
    staging: &mut [u8],
    level0: &[u8],
    guest_mips: Option<&[u8]>,
    descriptor: &Descriptor,
    shape: &Shape,
    plan: &UploadPlan,
) {
    let face_bytes = shape.expected_bytes / shape.faces as usize;
    let guest_face = descriptor
        .guest_mips
        .map(|(_, bytes)| bytes / shape.faces as usize)
        .unwrap_or(0);
    for piece in &plan.pieces {
        let dst = &mut staging[piece.offset as usize..piece.offset as usize + piece.len];
        match piece.source {
            PieceSource::Level0 { face } => {
                let src = &level0[face as usize * face_bytes..(face as usize + 1) * face_bytes];
                if shape.half_convert {
                    rg32_to_half_into(dst, src);
                } else {
                    dst.copy_from_slice(src);
                }
            }
            PieceSource::GuestLevel { face, level } => {
                let (w, h) = level_extent(descriptor.width, descriptor.height, level);
                let decoded = w as usize * h as usize * shape.bytes_per_texel;
                // The level's place in its face's chain:
                // every level below it, from level 1.
                let before: usize = (1..level)
                    .map(|below| {
                        let (bw, bh) = level_extent(descriptor.width, descriptor.height, below);
                        bw as usize * bh as usize * shape.bytes_per_texel
                    })
                    .sum();
                let at = face as usize * guest_face + before;
                let src = &guest_mips.expect("guest chain judged")[at..at + decoded];
                if shape.half_convert {
                    rg32_to_half_into(dst, src);
                } else {
                    dst.copy_from_slice(src);
                }
            }
            PieceSource::CpuChain => {
                build_mip_chain_into(
                    dst,
                    descriptor.width,
                    descriptor.height,
                    shape.built_faces(),
                    &level0[..face_bytes * shape.built_faces() as usize],
                    descriptor.gamma,
                    shape.levels,
                );
            }
        }
    }
}

/// The source texels one destination texel covers on an
/// axis halved from `src` to `dst`, with exact rational
/// weights: destination `i` covers `[i*src/dst,
/// (i+1)*src/dst)`, so a source texel's weight is its
/// overlap in units of `1/dst` and the weights sum to
/// `src`. An even axis gives two texels of equal weight;
/// an odd one spreads the last row or column over the
/// texels it actually falls in instead of dropping it.
/// At most three texels, since `src` is `2*dst` or
/// `2*dst + 1` (or both 1). Weights reduce by the axis
/// gcd, so an even axis weights 1 and 1 and its mean is
/// the plain four-texel arithmetic exactly, gamma
/// rounding included.
fn axis_spans(src: u32, dst: u32, i: u32) -> [(u32, u32); 3] {
    let (src, dst, i) = (u64::from(src), u64::from(dst), u64::from(i));
    let (lo, hi) = (i * src, (i + 1) * src);
    let first = lo / dst;
    let gcd = axis_gcd(src, dst);
    std::array::from_fn(|k| {
        let j = first + k as u64;
        if j >= src {
            return (0, 0);
        }
        let weight = hi.min((j + 1) * dst).saturating_sub(lo.max(j * dst));
        (j as u32, (weight / gcd) as u32)
    })
}

fn axis_gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// What one axis's reduced span weights sum to.
fn axis_total(src: u32, dst: u32) -> u32 {
    (u64::from(src) / axis_gcd(u64::from(src), u64::from(dst))) as u32
}

/// The rounded weighted mean of RGBA8 texels, weights
/// summing to `total`. Where the bytes are sRGB, the
/// colour channels average in linear space and
/// re-encode, as the hardware sampler filtering an sRGB
/// image does; alpha is never gamma coded and averages
/// plain either way. Decode and encode thresholds are
/// tabled once: a chain averages a whole texture, so a
/// `powf` a channel a texel is not affordable there.
fn weighted_average(texels: &[([u8; 4], u32)], total: u32, srgb: bool) -> [u8; 4] {
    if texels.iter().all(|(texel, _)| *texel == texels[0].0) {
        return texels[0].0;
    }
    let plain = |c: usize| {
        let sum: u64 = texels
            .iter()
            .map(|(texel, weight)| u64::from(texel[c]) * u64::from(*weight))
            .sum();
        ((sum + u64::from(total) / 2) / u64::from(total)) as u8
    };
    if !srgb {
        return [plain(0), plain(1), plain(2), plain(3)];
    }
    struct Tables {
        decode: [f32; 256],
        /// Linear value at the half-byte between `b` and
        /// `b + 1`: a mean past it rounds up to `b + 1`.
        encode_from: [f32; 255],
    }
    static TABLES: std::sync::OnceLock<Tables> = std::sync::OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        let decode_at = |encoded: f32| {
            if encoded <= 0.04045 {
                encoded / 12.92
            } else {
                ((encoded + 0.055) / 1.055).powf(2.4)
            }
        };
        Tables {
            decode: std::array::from_fn(|b| decode_at(b as f32 / 255.0)),
            encode_from: std::array::from_fn(|b| decode_at((b as f32 + 0.5) / 255.0)),
        }
    });
    let linear = |c: usize| {
        let mean = texels
            .iter()
            .map(|(texel, weight)| tables.decode[texel[c] as usize] * *weight as f32)
            .sum::<f32>()
            / total as f32;
        tables.encode_from.partition_point(|&from| mean >= from) as u8
    };
    [linear(0), linear(1), linear(2), plain(3)]
}

/// Box-filter a mip chain down from one RGBA8 image into
/// `dst`, laid out layer-major (every level of face 0,
/// then every level of face 1), and answer the levels
/// built: the whole chain to 1x1, capped at
/// `max_levels`, the guest's declared count where the
/// caller names it. `dst` holds exactly the chain's
/// bytes and every byte is written whole. The guest's
/// textures carry their own mip levels and the hardware
/// samples them; where only level 0 decoded, a minified
/// surface point-sampled from the full-size image reads
/// as dense speckle over the whole distant road rather
/// than as a road, which is what the chain prevents.
pub fn build_mip_chain_into(
    dst: &mut [u8],
    width: u32,
    height: u32,
    faces: u32,
    level0: &[u8],
    srgb: bool,
    max_levels: u32,
) -> u32 {
    let levels = full_chain_levels(width, height).min(max_levels.max(1));
    let face_texels = width as usize * height as usize;
    let mut face_at = 0usize;
    for face in 0..faces as usize {
        let base = face * face_texels * 4;
        dst[face_at..face_at + face_texels * 4]
            .copy_from_slice(&level0[base..base + face_texels * 4]);
        // Each level filters straight from the level
        // before it in the destination: no per-level
        // source or destination copy.
        let mut src_at = face_at;
        let mut dst_at = face_at + face_texels * 4;
        let (mut sw, mut sh) = (width, height);
        for _ in 1..levels {
            let (dw, dh) = ((sw / 2).max(1), (sh / 2).max(1));
            let (head, tail) = dst.split_at_mut(dst_at);
            let src = &head[src_at..];
            let out = &mut tail[..dw as usize * dh as usize * 4];
            let cols: Vec<_> = (0..dw).map(|x| axis_spans(sw, dw, x)).collect();
            let total = axis_total(sw, dw) * axis_total(sh, dh);
            for y in 0..dh {
                let rows = axis_spans(sh, dh, y);
                for x in 0..dw {
                    // Area-weighted average of the source
                    // texels this one covers, last row and
                    // column of an odd level included at
                    // their true weight.
                    let mut texels = [([0u8; 4], 0u32); 9];
                    let mut n = 0;
                    for (yy, wy) in rows {
                        if wy == 0 {
                            continue;
                        }
                        for (xx, wx) in cols[x as usize] {
                            if wx == 0 {
                                continue;
                            }
                            let at = (yy as usize * sw as usize + xx as usize) * 4;
                            texels[n] = ([src[at], src[at + 1], src[at + 2], src[at + 3]], wx * wy);
                            n += 1;
                        }
                    }
                    let mean = weighted_average(&texels[..n], total, srgb);
                    let at = (y as usize * dw as usize + x as usize) * 4;
                    out[at..at + 4].copy_from_slice(&mean);
                }
            }
            src_at = dst_at;
            dst_at += dw as usize * dh as usize * 4;
            sw = dw;
            sh = dh;
        }
        face_at = dst_at;
    }
    debug_assert_eq!(face_at, dst.len());
    levels
}

#[cfg(test)]
#[path = "texture_test.rs"]
mod judgement_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn descriptor() -> Descriptor {
        Descriptor {
            width: 64,
            height: 64,
            faces: 1,
            seam: TexelSeam::Rgba8,
            gamma: false,
            base_format: 0x0c,
            min_filter_linear: true,
            mag_filter_linear: true,
            addr_mode_u: 0,
            addr_mode_v: 0,
            lod_min: 0,
            levels: 1,
            mip_filter: 1,
            row_bytes: 256,
            raw_linear: None,
            guest_bytes_unwritten: false,
            guest_mips: None,
        }
    }

    fn limits() -> TextureLimits {
        TextureLimits {
            max_dimension_2d: 4096,
            max_dimension_cube: 4096,
            max_array_layers: 256,
        }
    }

    #[test]
    fn the_format_table_spells_gamma_for_the_byte_seam_alone() {
        assert_eq!(
            upload_format(TexelSeam::Rgba8, true),
            UploadFormat::Rgba8Srgb
        );
        assert_eq!(
            upload_format(TexelSeam::Rgba8, false),
            UploadFormat::Rgba8Unorm
        );
        for gamma in [false, true] {
            assert_eq!(
                upload_format(TexelSeam::Rgba16Float, gamma),
                UploadFormat::Rgba16Float
            );
            assert_eq!(
                upload_format(TexelSeam::Rg32Float, gamma),
                UploadFormat::Rg32Float
            );
        }
        for mode in 0..8 {
            assert!(address_mode(mode).is_some(), "mode {mode}");
        }
        assert_eq!(address_mode(8), None);
        assert_eq!(address_mode(5), Some(AddressMode::ClampToBorder));
        assert_eq!(address_mode(3), Some(AddressMode::MirrorClampToEdge));
    }

    #[test]
    fn row_aligned_conversion_loads_by_column_and_row() {
        let sources = [(0, ColourKind::Unorm8, 4), (0, ColourKind::Unorm8, 4)];
        let row = direct_convert_wgsl(0x1b, 0, true, &sources, 8, false, true);
        assert!(row.contains("push.s1_col"), "{row}");
        assert!(row.contains("i32(pos.x) * 2 + 1 + push.s0_col"), "{row}");
        assert!(!row.contains("_pitch"), "no pitch division stands: {row}");
        let gather = direct_convert_wgsl(0x1b, 0, true, &sources, 8, false, false);
        assert!(gather.contains("push.s1_pitch"), "{gather}");
        // Both spellings standing, the row load answers
        // whole beside its own push words.
        let both = direct_convert_wgsl(0x0d, 0, false, &sources[..1], 4, true, true);
        assert!(both.contains("push.s0_col"), "{both}");
        assert!(!both.contains("s0_offset"), "{both}");
    }

    #[test]
    fn depth_conversion_stores_only_its_lanes() {
        // (base format, stored lanes, shader output)
        for (base, lanes, out) in [
            (0x00, 1, "@location(0) f32"),
            (0x09, 1, "@location(0) f32"),
            (0x12, 1, "@location(0) f32"),
            (0x13, 1, "@location(0) f32"),
            (0x15, 2, "@location(0) vec2<f32>"),
        ] {
            for selector in 0..8 {
                let Some(spelling) = depth_spelling(base, selector << 12) else {
                    continue;
                };
                assert_eq!(spelling.convert_lanes(), lanes, "base {base:#x}");
                let wgsl = depth_convert_wgsl(spelling, 1, false);
                assert!(wgsl.contains(out), "base {base:#x} selector {selector}: {wgsl}");
                assert!(
                    !wgsl.contains("vec4<f32>(s") && !wgsl.contains("vec4<f32>(d"),
                    "no routed four-lane store stands: {wgsl}"
                );
            }
        }
        // X8U24 stores its pair depth-first whichever
        // selector routes the sampled view.
        for selector in 0..2 {
            let spelling = depth_spelling(0x15, selector << 12).expect("x8u24");
            assert!(
                depth_convert_wgsl(spelling, 1, false).contains("return vec2<f32>(d24, s);"),
                "selector {selector}"
            );
        }
    }

    #[test]
    fn descriptor_refusals_name_their_family_in_order() {
        let knobs = MipKnobs::default();
        // A face count no sampler names refuses first,
        // before the address modes are read.
        let mut bad = descriptor();
        bad.faces = 3;
        bad.addr_mode_u = 9;
        assert_eq!(
            judge_descriptor(&bad, false, limits(), Claims::default(), knobs)
                .expect_err("faces")
                .reason,
            IneligibleReason::Texture
        );
        // A non-square cube, and a cube past the layers.
        let mut cube = descriptor();
        cube.faces = 6;
        cube.height = 32;
        assert_eq!(
            judge_descriptor(&cube, true, limits(), Claims::default(), knobs)
                .expect_err("non-square cube")
                .reason,
            IneligibleReason::Texture
        );
        // The retained claim stands before the address
        // modes, and keep-earlier stands both down.
        let mut claimed = descriptor();
        claimed.guest_bytes_unwritten = true;
        claimed.addr_mode_v = 12;
        let claims = Claims {
            retained_claim: true,
            ..Claims::default()
        };
        assert_eq!(
            judge_descriptor(&claimed, false, limits(), claims, knobs)
                .expect_err("retained claim")
                .reason,
            IneligibleReason::Texture
        );
        let kept = Claims {
            keep_earlier: true,
            ..claims
        };
        assert_eq!(
            judge_descriptor(&claimed, false, limits(), kept, knobs)
                .expect_err("address mode")
                .reason,
            IneligibleReason::SamplerState
        );
        claimed.addr_mode_v = 2;
        assert!(judge_descriptor(&claimed, false, limits(), kept, knobs).is_ok());
        // One flat face replicates over a cube sampler;
        // a cube on a 2D sampler binds face 0.
        let shape = judge_descriptor(&descriptor(), true, limits(), Claims::default(), knobs)
            .expect("replicated face");
        assert_eq!((shape.layers, shape.faces, shape.built_faces()), (6, 1, 1));
        let mut six = descriptor();
        six.faces = 6;
        let shape =
            judge_descriptor(&six, false, limits(), Claims::default(), knobs).expect("face 0");
        assert_eq!((shape.layers, shape.faces, shape.built_faces()), (1, 6, 1));
        assert_eq!(shape.expected_bytes, 64 * 64 * 4 * 6);
    }

    #[test]
    fn the_guest_span_prices_blocks_chains_and_faces_whole() {
        // A compressed cube prices its blocks face by
        // face, not its decoded rows: 16x16 UBC3 is
        // 4x4 blocks of 16 bytes a face.
        let mut cube = descriptor();
        cube.width = 16;
        cube.height = 16;
        cube.faces = 6;
        cube.row_bytes = 64;
        cube.base_format = 0x87;
        assert_eq!(guest_span(&cube), 256 * 6);
        // Its declared chain adds each level's blocks
        // per face.
        cube.levels = 3;
        assert_eq!(guest_span(&cube), (256 + 64 + 16) * 6);
        // A plain mip cube prices the chain tail past
        // level 0's pitched rows, face by face.
        let mut mip = descriptor();
        mip.width = 4;
        mip.height = 4;
        mip.faces = 6;
        mip.row_bytes = 32;
        mip.levels = 3;
        assert_eq!(guest_span(&mip), 224 * 6);
        mip.faces = 1;
        assert_eq!(guest_span(&mip), 224);
        // A strided window keeps its wider pitch, and a
        // pitch under the Morton stride prices linear
        // rows where the padded stride prices the grid.
        let mut window = descriptor();
        window.width = 64;
        window.height = 32;
        window.row_bytes = 512;
        assert_eq!(guest_span(&window), 512 * 32);
        window.width = 720;
        window.height = 408;
        window.base_format = 0x15;
        window.row_bytes = 2944;
        assert_eq!(guest_span(&window), 2944 * 408);
        window.row_bytes = 4096;
        assert_eq!(guest_span(&window), 1024 * 512 * 4);
        // A raw payload naming linear levels prices
        // pitched rows whatever the pitch spells.
        window.raw_linear = Some(true);
        assert_eq!(guest_span(&window), 4096 * 408);
        // A format no block table sizes prices pitched
        // rows at the seam width, faces whole.
        window.base_format = 0x40;
        window.width = 4;
        window.height = 4;
        window.faces = 6;
        window.row_bytes = 8;
        assert_eq!(guest_span(&window), 16 * 4 * 6);
    }

    #[test]
    fn mip_verdicts_read_the_guest_declaration() {
        let knobs = MipKnobs::default();
        // One declared level: no invented chain. Declared
        // levels stop the chain at the declaration.
        assert_eq!(chain_levels(&descriptor(), knobs), 1);
        let mut declared = descriptor();
        declared.levels = 4;
        assert_eq!(chain_levels(&declared, knobs), 4);
        declared.levels = 99;
        assert_eq!(chain_levels(&declared, knobs), 7);
        // The diagnostic arm restores the invented chain.
        let invented = MipKnobs {
            guest_levels: false,
            generated: true,
        };
        assert_eq!(chain_levels(&descriptor(), invented), 7);
        // A video frame never, whatever it declares.
        let mut video = descriptor();
        video.base_format = 0x90;
        video.levels = 4;
        assert_eq!(chain_levels(&video, knobs), 1);
        // A float seam declares its candidate; generated
        // chains off keeps one level.
        let mut float = descriptor();
        float.seam = TexelSeam::Rgba16Float;
        float.levels = 3;
        assert_eq!(chain_levels(&float, knobs), 3);
        let off = MipKnobs {
            guest_levels: true,
            generated: false,
        };
        assert_eq!(chain_levels(&float, off), 1);
        assert_eq!(chain_levels(&declared, off), 1);
    }

    #[test]
    fn the_sampler_downgrades_only_what_cannot_filter() {
        let mut desc = descriptor();
        desc.lod_min = 9;
        desc.addr_mode_u = 5;
        let state = judge_sampler(&desc, 4, true, 8, true);
        assert!(state.min_linear && state.mag_linear && state.mip_linear);
        assert_eq!(state.addr_u, AddressMode::ClampToBorder);
        assert_eq!(state.lod_min, 3, "clamped inside the chain");
        assert_eq!(f32::from_bits(state.max_lod_bits), 3.0);
        assert_eq!(state.anisotropy, 8);
        // No linear filtering on the device: every leg
        // nearest, anisotropy withheld, never a refusal.
        let state = judge_sampler(&desc, 4, false, 8, true);
        assert!(!state.min_linear && !state.mag_linear && !state.mip_linear);
        assert_eq!(state.anisotropy, 1);
        // Nearest magnification does not withhold
        // anisotropy; a disabled mip filter does.
        desc.mag_filter_linear = false;
        assert_eq!(judge_sampler(&desc, 4, true, 8, true).anisotropy, 8);
        desc.mip_filter = 0;
        let state = judge_sampler(&desc, 4, true, 8, true);
        assert!(!state.mip_linear);
        assert_eq!(state.anisotropy, 1);
        // Mirror clamp without its feature degrades to
        // mirrored repeat on either axis; with it, exact.
        desc.addr_mode_u = 3;
        desc.addr_mode_v = 3;
        let state = judge_sampler(&desc, 4, true, 8, true);
        assert_eq!(state.addr_u, AddressMode::MirrorClampToEdge);
        assert_eq!(state.addr_v, AddressMode::MirrorClampToEdge);
        let state = judge_sampler(&desc, 4, true, 8, false);
        assert_eq!(state.addr_u, AddressMode::MirroredRepeat);
        assert_eq!(state.addr_v, AddressMode::MirroredRepeat);
        assert_eq!(anisotropy_ceiling(false, 16.0), 1.0);
        assert_eq!(anisotropy_ceiling(true, 0.5), 1.0);
        assert_eq!(anisotropy_cap(16, 7.5), 7);
        assert_eq!(effective_lod_min(20, 4), 3);
    }

    #[test]
    fn the_staging_ring_places_whole_or_refuses_whole() {
        let mut ring = StagingRing::new(64);
        assert_eq!(ring.place(10, 4).expect("first"), 0);
        assert_eq!(ring.place(8, 8).expect("aligned"), 16);
        assert_eq!(ring.pad(), 6);
        assert_eq!(
            ring.place(48, 4).expect_err("past the cap").reason,
            IneligibleReason::ResourceLimit
        );
        assert_eq!(ring.head(), 24, "the ring as it stood");
        assert_eq!(ring.refused(), 1);
        ring.rewind();
        assert_eq!(ring.place(10, 4).expect("after rewind"), 0);
    }

    #[test]
    fn byte_patch_entries_bound_every_thread_and_cover_whole() {
        // The spelled bytes decode back to the entries
        // whole, in the standing scratch's own shape.
        let spelled = |segments: &[(usize, usize, usize)], src_row: u32| {
            let mut bytes = Vec::with_capacity(byte_patch_entry_count(segments) * 16);
            spell_byte_patch_entries(segments, src_row, &mut bytes);
            assert_eq!(bytes.len(), bytes.capacity(), "reserved exact whole");
            bytes
                .chunks_exact(16)
                .map(|entry| {
                    [
                        u32::from_le_bytes(entry[0..4].try_into().expect("word")),
                        u32::from_le_bytes(entry[4..8].try_into().expect("word")),
                        u32::from_le_bytes(entry[8..12].try_into().expect("word")),
                        u32::from_le_bytes(entry[12..16].try_into().expect("word")),
                    ]
                })
                .collect::<Vec<_>>()
        };
        // One whole 720x408 surface segment, the logged
        // shape: bounded entries, every byte once.
        let entries = spelled(&[(0, 0, 720 * 408 * 4)], 720 * 4);
        assert!(entries.len() > 10_000, "dispatch stands wide");
        assert!(entries.iter().all(|entry| entry[2] as usize <= BYTE_PATCH_CHUNK));
        let covered: u32 = entries.iter().map(|entry| entry[2]).sum();
        assert_eq!(covered, 720 * 408 * 4);
        assert_eq!(entries[0], [0, 0, BYTE_PATCH_CHUNK as u32, 720 * 4]);
        let last = entries.last().expect("entries");
        assert_eq!(last[0] + last[2], 720 * 408 * 4);
        // Unaligned segments keep their offsets whole.
        let entries = spelled(&[(3, 5, 130), (200, 7, 1)], 64);
        assert_eq!(entries.len(), 4);
        assert_eq!(entries[0], [3, 5, 64, 64]);
        assert_eq!(entries[2], [131, 133, 2, 64]);
        assert_eq!(entries[3], [200, 7, 1, 64]);
    }

    #[test]
    fn the_ten_bit_table_replaces_the_search_whole() {
        let table = ten_bit_nearest_table();
        assert_eq!(table[0], 0);
        assert!(table.windows(2).all(|pair| pair[0] <= pair[1]));
        // Every byte's word decodes nearest among all
        // 1024, judged independently of the builder.
        let lane = |word: u32| -> f32 {
            let exp = word >> 5;
            if exp == 0 {
                (word & 0x1f) as f32 * (-19.0f32).exp2()
            } else {
                f32::from_bits(((exp + 112) << 23) | ((word & 0x1f) << 18))
            }
        };
        for (byte, &word) in table.iter().enumerate() {
            let decoded = (lane(word).clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u32;
            let err = decoded.abs_diff(byte as u32);
            for other in 0..1024u32 {
                let other_decoded =
                    (lane(other).clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u32;
                assert!(err <= other_decoded.abs_diff(byte as u32));
            }
        }
        let wgsl = colour_patch_wgsl(0x4100_0000, ColourKind::Unorm8);
        assert!(wgsl.contains("TEN_BIT_NEAREST[c]"));
        assert!(!wgsl.contains("word < 1024u"), "no per-byte search stands");
        let plain = colour_patch_wgsl(0x0000_0000, ColourKind::Unorm8);
        assert!(!plain.contains("TEN_BIT_NEAREST"), "table only where read");
    }
    #[test]
    fn plane_patch_entries_stand_a_chunk_at_a_time() {
        // A whole tight row of 960 DF32 samples: sixty
        // chunk entries where 960 word entries stood,
        // every word once in rising order.
        let segments = [(0usize, 0usize, 3840usize)];
        assert_eq!(plane_patch_entry_count(&segments), 60);
        let mut bytes = Vec::new();
        assert!(spell_plane_patch_entries(&segments, 4, 960, &mut bytes));
        assert_eq!(bytes.len(), 60 * 16);
        let entry = |at: usize| -> [u32; 4] {
            std::array::from_fn(|word| {
                u32::from_le_bytes(
                    bytes[at * 16 + word * 4..at * 16 + word * 4 + 4]
                        .try_into()
                        .expect("word"),
                )
            })
        };
        assert_eq!(entry(0), [0, 0, 960, 64 | (4 << 8)]);
        assert_eq!(entry(59), [3776, 3776, 960, 64 | (4 << 8)]);
        // An unaligned segment covers partial words at
        // both ends inside one chunk entry whole.
        let segments = [(2usize, 6usize, 5usize)];
        assert_eq!(plane_patch_entry_count(&segments), 1);
        let mut bytes = Vec::new();
        assert!(spell_plane_patch_entries(&segments, 2, 16, &mut bytes));
        assert_eq!(bytes.len(), 16);
        // A word standing twice refuses the plain
        // spelling: the atomic pair stands instead.
        let segments = [(0usize, 0usize, 4usize), (0, 8, 2)];
        let mut bytes = Vec::new();
        assert!(!spell_plane_patch_entries(&segments, 1, 16, &mut bytes));
        // The unique spelling carries no atomics; the
        // shared spelling keeps the masked pair.
        assert!(!plane_patch_wgsl(0x0126_6000, false, true, 1).contains("atomic"));
        assert!(plane_patch_wgsl(0x0126_6000, false, false, 1).contains("atomicAnd"));
        assert!(!plane_patch_wgsl(0, true, true, 1).contains("atomic"));
    }
}

