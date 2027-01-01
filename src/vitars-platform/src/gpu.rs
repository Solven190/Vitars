//! The shared cube render pipeline. The WGSL shader, vertex layout, and per-draw
//! encoding live here once so every native front end draws identically.
//!
//! [`DrawBatch`] is the neutral, GPU-free seam: the runtime turns its captured
//! GXM scene into a list of these, and [`the Vulkan renderer`] (behind the `gpu`
//! feature) draws them. Keeping `DrawBatch` free of any Vulkan types lets the
//! engine-agnostic runtime produce it without pulling in a GPU stack.

/// A renderer diagnostic, at `debug` on the `vitars::gxm` target.
///
/// # Why these are not `eprintln!`
/// Renderer diagnostics go through `tracing` so the Android shell and desktop can
/// route them by level and target - including the recompiler's own per-scene verdict,
/// the one line that says whether a frame's draws were really recompiled or quietly
/// fell back.
///
/// Read them with `RUST_LOG=vitars::gxm=debug`. Anything that means the
/// renderer DEGRADED - a fallback, a dropped draw, an approximated state - goes through
/// [`report_warn`] instead, so it survives the default `warn` filter on both engines
/// without anyone having to know to ask for it.
macro_rules! report {
    ($($arg:tt)*) => { tracing::debug!(target: "vitars::gxm", $($arg)*) };
}

/// A renderer diagnostic that means the output is WRONG or approximated. Always visible
/// at the default filter - see [`report`].
macro_rules! report_warn {
    ($($arg:tt)*) => { tracing::warn!(target: "vitars::gxm", $($arg)*) };
}

/// A STATUS line: something the panel should carry, that is NOT a defect.
///
/// # The rule this exists to enforce
/// A WARNING IS A CLAIM THAT SOMETHING IS BROKEN AND OWED A FIX. Before writing
/// `report_warn!`, ask what you would FIX on reading the line; if there is no answer, it is
/// status and belongs here. The frame's pass structure, a precompile count, a texture working
/// set, "the state is live", "the tallies are clean" - none of those are defects, and filing
/// them at `warn` made the one channel a phone has unreadable: the genuine findings sat
/// between twenty copies of a trace, and a user could not tell a defect from a heartbeat.
///
/// This is NOT a way to quieten an inconvenient warning. Lowering a real warning is silencing
/// it. Status rides at `info` on its own target, which the web logging layer forces ON
/// regardless of `VITARS_LOG` and renders in the panel's own STATUS section - so nothing
/// that used to be visible stops being visible. It is sorted, not hidden.
#[allow(unused_macros)]
macro_rules! report_status {
    ($($arg:tt)*) => { tracing::info!(target: "vitars::status", $($arg)*) };
}


/// One ready-to-draw batch: a model-view-projection matrix and the raw vertex and
/// index bytes, already snapshotted from guest memory. The vertex layout is the
/// cube's fixed-function format (see [`CUBE_SHADER`]): position `float32x3` at
/// offset 0, color `unorm8x4` at offset 12, stride 16.
#[derive(Clone, Debug, PartialEq)]
pub struct DrawBatch {
    /// Column-major 4x4 MVP matrix (the guest's vertex default uniform buffer).
    pub mvp: [f32; 16],
    /// Interleaved vertex bytes, stride 16.
    pub vertices: Vec<u8>,
    /// Index buffer bytes.
    pub indices: Vec<u8>,
    /// Number of indices to draw.
    pub index_count: u32,
    /// True if indices are 32-bit; false for 16-bit (the cube uses 16-bit).
    pub index_u32: bool,
}


// General GXM renderer seam
//
// [`the Vulkan renderer`] above is the fixed-function 3D-cube path (one shader, one
// vertex layout, opaque depth-tested). A real 2D title needs more: per-draw
// coordinate spaces, textured sprites, and alpha blending in submission order.
// [`RenderScene`] is the neutral, GPU-free seam for that - the runtime decodes a
// captured GXM scene into it (reusing the exact interpretation its software
// rasterizer uses, so the two agree), and [`the Vulkan renderer`] (behind `gpu`) draws
// it. Keeping the decode in the runtime and only the draw here means the GPU
// renderer never touches guest memory or a GXM enum - it sees canonical vertices
// and a linear RGBA8 texture, and stays the faithful GPU twin of the software
// oracle.

/// The coordinate space a general draw's vertex positions live in, recovered by
/// the runtime from the draw's vertex layout - the same [`Space`] the software
/// rasterizer uses. Determines both the vertex transform and whether the draw is
/// depth-tested (only `Mvp` is; the 2D spaces paint in submission order).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DrawSpace {
    /// Object space transformed by a captured column-major 4x4 MVP uniform (the 3D
    /// path): perspective divide, GL-style clip z, depth-tested opaque.
    Mvp([f32; 16]),
    /// Clip coordinates emitted directly, in [-1, 1] (a fullscreen pass).
    Ndc,
    /// Screen pixels in [0, surface] with Y down (2D sprite quads whose vertex
    /// program baked the pixel-to-clip transform).
    Pixel,
}


/// A decoded, GPU-ready texture: a tightly-packed linear `Rgba8Unorm` image plus a
/// content/identity `key` the renderer caches uploads by, so an unchanged texture
/// (the common case - a font atlas or background reused every frame) is uploaded
/// once and then only bound. `rgba` is shared (`Arc`) so re-handing the same
/// texture to the renderer each frame is a pointer copy, not a pixel copy.
/// The layout of [`GxmTexture::rgba`], and the only two the renderer uploads.
///
/// Deliberately a closed set of two rather than "whatever the guest format was". The decoders
/// converge every one of the guest's several dozen formats onto one of these, so the renderer,
/// the software rasterizer and the upload path each handle two cases and not fifty - and a
/// format added later has to pick one, rather than silently arriving as bytes nobody sizes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TexelSeam {
    /// Four `u8` lanes per texel, normalized. Every colour format lands here.
    Rgba8,
    /// Four IEEE binary16 lanes per texel, little-endian. Exact for the guest's own F16
    /// formats, which is the point: these carry data, and a re-encode would defeat the reason
    /// for the wider seam.
    Rgba16Float,
    /// Two IEEE binary32 lanes per texel, little-endian: the guest's F32F32, exactly. NOT
    /// filterable in core Vulkan, so a unit bound to one is laid out unfilterable with a nearest
    /// sampler ([`gxm::SamplerDim::TwoF32`]).
    Rg32Float,
}

impl TexelSeam {
    /// Bytes one texel occupies in `rgba`.
    pub fn bytes_per_texel(self) -> usize {
        match self {
            TexelSeam::Rgba8 => 4,
            TexelSeam::Rgba16Float => 8,
            TexelSeam::Rg32Float => 8,
        }
    }

    /// The seam an ordinary guest texture of `base_format`
    /// decodes onto. Float formats carry values past one
    /// and below a byte step, and signed formats carry
    /// values below zero: through the byte seam both clamp
    /// to `[0, 1]` at eight bits, which a tone-map or a
    /// normal read answers as black. They widen to half
    /// lanes, unclamped; F32F32 keeps its exact 32-bit
    /// lanes. Unsigned and byte formats keep their exact
    /// byte semantics, gamma included.
    pub fn for_base_format(base_format: u32) -> TexelSeam {
        match base_format {
            // F16, F16F16, F32, F32M, SE5M9M9M9,
            // F11F11F10, U2F10F10F10, F16F16F16F16.
            0x0b | 0x11 | 0x12 | 0x13 | 0x19 | 0x1a | 0x9a | 0x1b => TexelSeam::Rgba16Float,
            // S8, S5S5U6, S8S8, S16, S8S8S8S8, S16S16,
            // S32, S16S16S16S16, S8S8S8, SBC4, SBC5.
            0x01 | 0x06 | 0x08 | 0x0a | 0x0d | 0x10 | 0x18 | 0x1d | 0x99 | 0x89 | 0x8b => {
                TexelSeam::Rgba16Float
            }
            0x1e => TexelSeam::Rg32Float,
            _ => TexelSeam::Rgba8,
        }
    }
}

/// Whether `base_format` widens to the half seam: a float
/// or signed descriptor whose sample carries values the
/// byte seam clamps away. F16F16F16F16 is already half
/// lanes whole and answers false; its decode is identity.
pub fn wide_base_format(base_format: u32) -> bool {
    matches!(
        base_format,
        0x0b | 0x11 | 0x12 | 0x13 | 0x19 | 0x1a | 0x9a
            | 0x01 | 0x06 | 0x08 | 0x0a | 0x0d | 0x10 | 0x18 | 0x1d | 0x99 | 0x89 | 0x8b
    )
}

/// Decode an IEEE-754 half-float to f32. The exponent
/// field rebases by bits alone: this runs a lane at a
/// time over whole surfaces in the substitute encode and
/// the guest texture decode, where a `powi` a lane priced
/// the conversion, not the texel. A NaN half keeps the
/// canonical NaN (sign included) the arithmetic spelling
/// landed on, never its payload.
pub fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = (h >> 10) & 0x1f;
    let mant = (h & 0x3ff) as u32;
    let bits = match exp {
        // Subnormal: mant * 2^-24, exact in one multiply.
        0 => return f32::from_bits(sign | (mant as f32 * f32::from_bits(103 << 23)).to_bits()),
        0x1f if mant == 0 => 0x7f80_0000,
        0x1f => f32::NAN.to_bits(),
        _ => ((exp as u32 + 112) << 23) | (mant << 13),
    };
    f32::from_bits(sign | bits)
}

/// A half lane as an unsigned small float: 5 exponent
/// bits (bias 15) over `mant` mantissa bits, no sign,
/// rounded half up, negative, zero and NaN writing 0 and
/// anything past the largest finite value saturating to
/// it. The half and the lane share their exponent field,
/// so the encode is one mantissa rounding on the bits
/// alone: widening to f32 and narrowing back priced
/// every texel of a float surface's substitute encode
/// and writeback, where three lanes a texel paid it.
/// One compare judges the lanes that write zero whole:
/// a positive finite half or infinity is at most
/// `0x7c00` in its bits, and every NaN and negative
/// half past it, so the sign and non-finite branches a
/// lane paid are the one mask below. Infinity rounds
/// past the largest finite lane and saturates onto it,
/// as the branch it replaces spelled it.
#[inline]
pub fn half_to_unsigned_float(h: u16, mant: u32) -> u32 {
    let max_finite = (30 << mant) | ((1 << mant) - 1);
    let rounded = (u32::from(h) + (1 << (9 - mant))) >> (10 - mant);
    rounded.min(max_finite) & lane_keep(h)
}

/// All ones where a half lane keeps its encoded value,
/// zero where it writes zero: at most `0x7c00` is a
/// positive finite half or infinity, past it a NaN or
/// a negative half, in bit order whole.
#[inline]
fn lane_keep(h: u16) -> u32 {
    ((u32::from(h).wrapping_sub(0x7c01) as i32) >> 31) as u32
}

/// A half alpha as the 2-bit unorm lane of U2F10F10F10:
/// clamped to [0, 1], scaled by three, rounded half up,
/// NaN writing 0. The thresholds are the sixths, judged
/// on the bits: the widening priced the fourth lane of
/// every texel beside [`half_to_unsigned_float`]. A
/// positive half orders by its bits whole, so the first
/// half at or past each sixth - `0x3156`, `0x3800` and
/// `0x3aab` for one, three and five sixths - names the
/// lane by three compares counted, infinity past every
/// threshold, and the one mask beside it writes the
/// NaN and negative lanes zero, where the exponent
/// branches a lane paid are gone.
#[inline]
pub fn half_to_unorm2(h: u16) -> u32 {
    (u32::from(h >= 0x3156) + u32::from(h >= 0x3800) + u32::from(h >= 0x3aab)) & lane_keep(h)
}

/// Three half lanes in memory order as an SE5M9M9M9
/// word: three 9-bit mantissas under the finest shared
/// 5-bit exponent the largest lane fits, rounded half
/// up, negative and NaN lanes writing 0, a lane past
/// the largest word saturating every mantissa as the
/// exponent search it replaces fell off its end. The
/// candidate exponent is the largest lane's own, one
/// past its field, corrected by the one step the 511.5
/// mantissa bound allows: widening each lane to f32 and
/// searching the exponent from zero priced every texel
/// of a float surface's substitute encode and writeback
/// at up to thirty-two roundings a lane.
pub fn halves_to_se5(lanes: [u16; 3]) -> u32 {
    // A positive finite half orders by its bits whole;
    // negative and NaN lanes clean to zero, and a
    // positive infinity saturates the word whole.
    let mut clean = [0u16; 3];
    for (dst, h) in clean.iter_mut().zip(lanes) {
        if h == 0x7c00 {
            return (31 << 27) | (0x1ff << 18) | (0x1ff << 9) | 0x1ff;
        }
        if h < 0x7c00 {
            *dst = h;
        }
    }
    let top = clean[0].max(clean[1]).max(clean[2]);
    if top == 0 {
        return 0;
    }
    let top_exp = u32::from(top >> 10);
    let mut exp = if top_exp > 0 {
        top_exp + 1
    } else {
        // A subnormal top: its mantissa's leading bit
        // names the exponent, eight below it.
        (31 - u32::from(top).leading_zeros()).saturating_sub(8)
    };
    // Only the largest lane can pass the bound, so it
    // alone judges the correction before every lane
    // spells its mantissa at the settled exponent.
    if se5_mantissa(top, exp) > 0x1ff {
        if exp == 31 {
            return (31 << 27) | (0x1ff << 18) | (0x1ff << 9) | 0x1ff;
        }
        exp += 1;
    }
    let m = clean.map(|h| se5_mantissa(h, exp));
    (exp << 27) | (m[2] << 18) | (m[1] << 9) | m[0]
}

/// One clean half lane's SE5M9M9M9 mantissa at shared
/// exponent `exp`: the lane scaled by 2^(24-exp),
/// rounded half up, on its significand bits alone.
fn se5_mantissa(h: u16, exp: u32) -> u32 {
    if h == 0 {
        return 0;
    }
    let e = u32::from(h >> 10);
    // The value is `sig` scaled by 2^-shift at the
    // shared exponent; a subnormal lane's significand
    // carries no implicit one.
    let (sig, shift) = if e == 0 {
        (u32::from(h & 0x3ff), exp as i32)
    } else {
        (1024 + u32::from(h & 0x3ff), exp as i32 + 1 - e as i32)
    };
    if shift < 0 {
        sig << (-shift) as u32
    } else if shift >= 12 {
        // Below half of one mantissa step whole: the
        // significand never reaches 2048.
        0
    } else if shift == 0 {
        sig
    } else {
        (sig + (1 << (shift - 1))) >> shift
    }
}

/// One SE5M9M9M9 lane - a 9-bit mantissa under the
/// shared exponent, value `mantissa` scaled by
/// 2^(exp-24) - as the half it widens to. The lane is
/// exact in a half whole, subnormal spellings
/// included, so the widening is its leading bit
/// naming the half's exponent field, never a rounding:
/// through f32 and back priced every texel of a float
/// surface's substitute reconstruction.
pub fn se5_lane_to_half(mantissa: u32, exp: u32) -> u16 {
    if mantissa == 0 {
        return 0;
    }
    let lead = 31 - mantissa.leading_zeros();
    if exp + lead <= 9 {
        // A half subnormal: the lane in units of 2^-24.
        (mantissa << exp) as u16
    } else {
        (((exp + lead - 9) << 10) | ((mantissa << (10 - lead)) & 0x3ff)) as u16
    }
}

/// One SE5M9M9M9 lane as the byte a sample reads: its
/// value clamped to one, scaled by 255, rounded half
/// up, on the bits alone beside [`se5_lane_to_half`].
pub fn se5_lane_to_byte(mantissa: u32, exp: u32) -> u8 {
    if mantissa == 0 {
        return 0;
    }
    if exp >= 24 {
        return 255;
    }
    let shift = 24 - exp;
    if mantissa >= 1 << shift {
        return 255;
    }
    ((mantissa * 255 + (1 << (shift - 1))) >> shift) as u8
}

/// One unsigned small-float lane - 5 exponent bits (bias
/// 15) over `mant` mantissa bits, no sign, the F11F11F10
/// and U2F10F10F10 lanes - as the byte a sample reads:
/// its value clamped to one, scaled by 255, rounded half
/// up, beside [`se5_lane_to_byte`]. The lane is a dyadic
/// value whole, so the float decode and clamp it
/// replaces landed on this scaling exactly; widening
/// through f32 priced every texel a byte seam or the
/// software decoder read of a packed-float surface. A
/// lane has only 1,024 or 2,048 spellings, so the byte
/// is tabled by the scaling itself at compile time, as
/// the S8 halves are tabled beside their decode.
pub fn small_float_lane_to_byte(bits: u32, mant: u32) -> u8 {
    if mant == 5 {
        SMALL_FLOAT5_BYTE[(bits & 0x3ff) as usize]
    } else {
        SMALL_FLOAT6_BYTE[(bits & 0x7ff) as usize]
    }
}

const fn small_float_lane_byte(bits: u32, mant: u32) -> u8 {
    let exp = bits >> mant;
    if exp >= 15 {
        return 255;
    }
    let frac = bits & ((1 << mant) - 1);
    // The value is `sig` scaled by 2^-shift, subnormal
    // lanes carrying no implicit one.
    let (sig, shift) = if exp == 0 {
        (frac, mant + 14)
    } else {
        ((1 << mant) | frac, mant + 15 - exp)
    };
    ((sig * 255 + (1 << (shift - 1))) >> shift) as u8
}

const SMALL_FLOAT5_BYTE: [u8; 1024] = {
    let mut table = [0u8; 1024];
    let mut bits = 0;
    while bits < 1024 {
        table[bits] = small_float_lane_byte(bits as u32, 5);
        bits += 1;
    }
    table
};

const SMALL_FLOAT6_BYTE: [u8; 2048] = {
    let mut table = [0u8; 2048];
    let mut bits = 0;
    while bits < 2048 {
        table[bits] = small_float_lane_byte(bits as u32, 6);
        bits += 1;
    }
    table
};

/// One half lane as the byte a sample reads: its value
/// clamped to [0, 1], scaled by 255, rounded half up,
/// beside [`small_float_lane_to_byte`]. The widened
/// value and its product are exact in f32 whole, so
/// the clamp it replaces landed on this scaling: the
/// significand scaled by 255 at the lane's own shift,
/// the exponent clamped at one so a lane past it
/// saturates, and the mask naming the spellings that
/// read zero - every negative lane and every NaN,
/// infinity reading 255. A subnormal lane's spelling
/// here lands on zero, as its value does. Widening
/// through f32 priced every texel a byte seam or the
/// software decoder read of an F16F16 surface.
#[inline]
pub fn half_lane_to_byte(h: u16) -> u8 {
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x3ff);
    let shift = 25 - exp.min(15);
    let byte = (((1024 + mant) * 255 + (1 << (shift - 1))) >> shift).min(255);
    let valid = u32::from(h <= 0x7c00).wrapping_neg();
    (byte & valid) as u8
}

/// `t` scaled by 2^`e`, rounded to the 24-bit
/// significand an f32 product lands on, then to the
/// byte, half up: the slow spelling the byte lanes
/// below take only where that intermediate rounding
/// can cross a byte midpoint.
fn scaled_product_to_byte(t: u64, e: i32) -> u8 {
    let mut t = t;
    let mut e = e;
    let bits = 64 - t.leading_zeros();
    if bits > 24 {
        let shift = bits - 24;
        let dropped = t & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        t >>= shift;
        if dropped > half || (dropped == half && t & 1 == 1) {
            t += 1;
        }
        e += shift as i32;
    }
    if e >= 0 {
        return (t << e) as u8;
    }
    let shift = (-e) as u32;
    if shift >= 40 {
        return 0;
    }
    ((t + (1 << (shift - 1))) >> shift) as u8
}

/// `raw` rounded to the 24-bit significand its f32
/// conversion lands on, ties to even.
fn f32_rounded_integer(raw: u32) -> u64 {
    let raw = u64::from(raw);
    let bits = 64 - raw.leading_zeros();
    if bits <= 24 {
        return raw;
    }
    let shift = bits - 24;
    let dropped = raw & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    let mut rounded = raw >> shift;
    if dropped > half || (dropped == half && rounded & 1 == 1) {
        rounded += 1;
    }
    rounded << shift
}

/// One f32 lane, by its bits, as the byte a sample
/// reads: clamped to [0, 1], scaled by 255, rounded
/// half up, beside [`half_lane_to_byte`]. The exact
/// scaling is the significand times 255 at the lane's
/// own shift; the f32 product it replaces rounded to
/// 24 bits first, and that rounding is observable only
/// where the exact product sits within half an f32
/// step below a byte midpoint - under 129 of the
/// scaled units the remainder counts - so those lanes
/// alone spell the product rounding, in
/// [`scaled_product_to_byte`]. Negative lanes and NaNs
/// read zero, a lane at or past one and infinity read
/// 255, and a lane under 2^-9 rounds to zero whole.
/// The clamp, product and round priced every texel a
/// byte seam read of an F32 or F32F32 surface.
#[inline]
pub fn f32_lane_to_byte(bits: u32) -> u8 {
    let exp = (bits >> 23) & 0xff;
    if bits < 0x3f80_0000 && exp >= 118 {
        let sig = (bits & 0x7f_ffff) | 0x80_0000;
        let scaled = ((sig * 255) >> (126 - exp)) + 0x80_0000;
        if scaled & 0xff_ffff >= 0xff_ff00 {
            return scaled_product_to_byte(u64::from(sig) * 255, exp as i32 - 150);
        }
        return (scaled >> 24) as u8;
    }
    if bits >> 31 == 1 || exp <= 117 || (exp == 255 && bits & 0x7f_ffff != 0) {
        return 0;
    }
    255
}

/// One 32-bit unsigned lane as the byte a sample
/// reads: over u32::MAX, scaled by 255, rounded half
/// up, beside [`f32_lane_to_byte`]. The f32 spelling
/// it replaces divided by 2^32 whole - u32::MAX itself
/// rounds there - after rounding the lane to a 24-bit
/// significand, and its product rounded again; both
/// roundings together move the scaled value by under
/// 65,408 of the units the remainder counts, so only a
/// lane within that window of a byte midpoint spells
/// them, the rest landing on the exact scaling by
/// 2^32. The conversion, division and round priced
/// every texel a byte seam or the software decoder
/// read of a U32 or U32U32 surface.
#[inline]
pub fn unorm32_to_byte(raw: u32) -> u8 {
    let scaled = u64::from(raw) * 255 + (1 << 31);
    let rem = scaled as u32;
    if rem.wrapping_add(65_536) < 131_072 {
        let rounded = f32_rounded_integer(raw);
        if rounded >= 1 << 32 {
            return 255;
        }
        return scaled_product_to_byte(rounded * 255, -32);
    }
    (scaled >> 32) as u8
}

/// One 32-bit signed lane, by its bits, as the byte a
/// sample reads: over i32::MAX, negatives reading
/// zero, scaled by 255, rounded half up, beside
/// [`unorm32_to_byte`]. The f32 spelling it replaces
/// divided by 2^31 whole - i32::MAX itself rounds
/// there - with the same two roundings moving the
/// scaled value by under 24,544 of the units the
/// remainder counts, so only a lane within that window
/// of a byte midpoint spells them.
#[inline]
pub fn snorm32_to_byte(raw: u32) -> u8 {
    let raw = raw & !((raw as i32 >> 31) as u32);
    let scaled = u64::from(raw) * 255 + (1 << 30);
    let rem = (scaled & 0x7fff_ffff) as u32;
    if (rem + 32_768) & 0x7fff_ffff < 65_536 {
        let rounded = f32_rounded_integer(raw);
        if rounded >= 1 << 31 {
            return 255;
        }
        return scaled_product_to_byte(rounded * 255, -31);
    }
    (scaled >> 31) as u8
}

/// One 24-bit unsigned depth lane as the byte a
/// sample reads: over 16,777,215, scaled by 255,
/// rounded half up, beside [`unorm32_to_byte`]. The
/// exact scaling divides by 65,793, the depth maximum
/// being 255 of those; the f32 quotient it replaces
/// rounded the 127 byte midpoints from byte 129 up
/// one depth step early, so the offset steps at the
/// first of those depths, 8,454,400, and the oracle
/// beside this sweeps every depth whole. The
/// conversion, division and round priced every texel
/// a byte seam or the software decoder read of an
/// X8U24 surface.
#[inline]
pub fn unorm24_to_byte(depth: u32) -> u8 {
    ((depth + 32_896 + u32::from(depth >= 8_454_400)) / 65_793) as u8
}

/// One 10-bit unsigned lane as the byte a sample
/// reads: over 1,023, scaled by 255, rounded half up,
/// beside [`unorm24_to_byte`]. A lane has only 1,024
/// spellings, so the byte is tabled by the scaling
/// itself at compile time, as the small-float lanes
/// are tabled; the division and round priced every
/// texel a byte seam or the software decoder read of
/// a U2U10U10U10 surface, three lanes and the alpha
/// division beside them.
#[inline]
pub fn unorm10_to_byte(lane: u32) -> u8 {
    UNORM10_BYTE[(lane & 0x3ff) as usize]
}

const UNORM10_BYTE: [u8; 1024] = {
    let mut table = [0u8; 1024];
    let mut lane = 0;
    while lane < 1024 {
        table[lane] = ((lane * 255 + 511) / 1023) as u8;
        lane += 1;
    }
    table
};

/// One 5-bit signed lane as the byte a sample reads:
/// over 15, clamped to [-1, 1], mapped to [0, 255],
/// rounded half up, beside [`unorm10_to_byte`]. The
/// exact scaling is the lane plus 15, times 17 over
/// two; the f32 quotient it replaces landed just
/// below the byte midpoint on the four lanes -14,
/// -12, -10 and -8, so those four alone read one
/// under the half-up scaling, and the oracle beside
/// this sweeps every lane whole. A lane has only 32
/// spellings, so the byte is tabled by the scaling
/// itself at compile time, as the 10-bit lanes are
/// tabled; the sign extension, division, clamp and
/// round priced every texel a byte seam or the
/// software decoder read of an S5S5U6 surface, twice
/// a texel.
#[inline]
pub fn snorm5_to_byte(lane: u32) -> u8 {
    SNORM5_BYTE[(lane & 0x1f) as usize]
}

const SNORM5_BYTE: [u8; 32] = {
    let mut table = [0u8; 32];
    let mut lane = 0;
    while lane < 32 {
        let signed = if lane & 0x10 != 0 {
            lane as i32 - 32
        } else {
            lane as i32
        };
        let t = if signed + 15 > 0 { signed + 15 } else { 0 };
        let early = if t % 2 == 1 && t < 9 { 1 } else { 0 };
        table[lane] = ((t * 17 + 1) / 2 - early) as u8;
        lane += 1;
    }
    table
};

/// One 8-bit signed lane as the byte a sample reads:
/// over 127, negatives reading zero, scaled by 255,
/// rounded half up, beside [`snorm5_to_byte`]. No
/// lane lands on a byte midpoint - that would need
/// 510 times the lane to equal 127 times an odd
/// number - so the f32 quotient it replaces landed
/// on this scaling whole, and the oracle beside this
/// sweeps every byte. A lane has only 256 spellings,
/// so the byte is tabled by the scaling itself at
/// compile time, as the 5-bit lanes are tabled; the
/// conversion, division and round priced every texel
/// a byte seam or the software decoder read of an
/// S8S8 surface, twice a texel.
#[inline]
pub fn snorm8_to_byte(byte: u8) -> u8 {
    SNORM8_BYTE[byte as usize]
}

const SNORM8_BYTE: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut byte = 0;
    while byte < 256 {
        let signed = if byte < 128 { byte as u32 } else { 0 };
        table[byte] = ((signed * 255 + 63) / 127) as u8;
        byte += 1;
    }
    table
};

/// One byte lane over 255 as the significand of a float
/// format with `mant` mantissa bits, with the value's
/// own exponent: the byte attachment's float encode
/// spelled on the integers alone, where dividing by 255
/// in f32 and narrowing priced every texel of a float
/// surface held on bytes. No byte over 255 lands on a
/// rounding tie - a tie is dyadic, and 255 shares no
/// factor with a power of two - so rounding half up on
/// the scaled byte is the nearest the float division
/// and narrowing landed, ties to even included. A byte
/// has only 256 spellings, so each width's encode is
/// tabled by this scaling at compile time, as the
/// U2F10F10F10 nearest word is tabled beside its encode.
const fn unorm8_significand(c: u8, mant: u32) -> (i32, u32) {
    let lead = 31 - (c as u32).leading_zeros() as i32;
    // The value sits in [2^(lead-8), 2^(lead-7)) unless
    // the byte's top bits carry it over the upper bound.
    let mut exp = if (c as u32) << 7 >= 255 << lead {
        lead - 7
    } else {
        lead - 8
    };
    let shift = (mant as i32 - exp) as u32;
    let mut sig = (((c as u64) << shift) + 127) / 255;
    if sig == 1 << (mant + 1) {
        sig >>= 1;
        exp += 1;
    }
    (exp, sig as u32)
}

const UNORM8_HALF: [u16; 256] = {
    let mut table = [0u16; 256];
    let mut c = 1;
    while c < 256 {
        let (exp, sig) = unorm8_significand(c as u8, 10);
        table[c] = (((exp + 15) as u32) << 10 | (sig - 1024)) as u16;
        c += 1;
    }
    table
};

const UNORM8_F32: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut c = 1;
    while c < 256 {
        let (exp, sig) = unorm8_significand(c as u8, 23);
        table[c] = ((exp + 127) as u32) << 23 | (sig - (1 << 23));
        c += 1;
    }
    table
};

const UNORM8_SMALL5: [u16; 256] = {
    let mut table = [0u16; 256];
    let mut c = 1;
    while c < 256 {
        let (exp, sig) = unorm8_significand(c as u8, 5);
        table[c] = (((exp + 15) as u32) << 5 | (sig - 32)) as u16;
        c += 1;
    }
    table
};

const UNORM8_SMALL6: [u16; 256] = {
    let mut table = [0u16; 256];
    let mut c = 1;
    while c < 256 {
        let (exp, sig) = unorm8_significand(c as u8, 6);
        table[c] = (((exp + 15) as u32) << 6 | (sig - 64)) as u16;
        c += 1;
    }
    table
};

/// A byte lane over 255 as the half it encodes to on a
/// byte attachment: the value is normal in a half whole,
/// a byte step standing far above the subnormal range.
pub fn unorm8_to_half(c: u8) -> u16 {
    UNORM8_HALF[c as usize]
}

/// A byte lane over 255 as the f32 it encodes to on a
/// byte attachment.
pub fn unorm8_to_f32(c: u8) -> f32 {
    f32::from_bits(UNORM8_F32[c as usize])
}

/// A byte lane over 255 as an unsigned small float -
/// 5 exponent bits (bias 15) over `mant` mantissa bits,
/// no sign - the F11F11F10 encode a byte attachment
/// spells.
pub fn unorm8_to_unsigned_float(c: u8, mant: u32) -> u32 {
    if mant == 5 {
        u32::from(UNORM8_SMALL5[c as usize])
    } else {
        u32::from(UNORM8_SMALL6[c as usize])
    }
}

/// Encode an f32 as an IEEE-754 half-float,
/// round-to-nearest-even, overflow saturating to
/// infinity and underflow through the subnormals.
pub fn f32_to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let round = u32::from(
            (m >> (shift - 1)) & 1 == 1 && (m & ((1 << (shift - 1)) - 1) != 0 || half & 1 == 1),
        );
        return sign | (half + round) as u16;
    }
    let half = ((e as u32) << 10) | (mant >> 13);
    let round = u32::from(mant & 0x1000 != 0 && (mant & 0x0fff != 0 || half & 1 == 1));
    sign | (half + round) as u16
}

/// One guest texel of a wide base format as the float
/// lanes a sample reads, routed by the selector exactly
/// as the byte decode routes its lanes - the same fills,
/// the same outer-lane swaps - with the lane values
/// themselves unclamped: float lanes keep values past
/// one and below a byte step, signed lanes keep their
/// sign. The one decoder the ordinary texture decode,
/// the target overlay and the conversion shader mirror,
/// so the three spellings of a sample cannot drift.
/// `None` for a base that does not widen, and for the
/// signed block formats: a block texel has no guest
/// bytes of its own, so only the block decoder spells it.
pub fn decode_wide_texel(base_format: u32, sel: u32, guest: &[u8]) -> Option<[f32; 4]> {
    let byte = |i: usize| guest.get(i).copied().unwrap_or(0);
    let word16 = |i: usize| u16::from_le_bytes([byte(i * 2), byte(i * 2 + 1)]);
    let word32 = u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]);
    let snorm = |v: i32, max: i32| (v as f32 / max as f32).max(-1.0);
    let small = |bits: u32, mant_bits: u32| -> f32 {
        let exp = bits >> mant_bits;
        let mant = bits & ((1 << mant_bits) - 1);
        let scale = (1u32 << mant_bits) as f32;
        if exp == 0 {
            mant as f32 / scale * f32::from_bits(113 << 23)
        } else {
            (1.0 + mant as f32 / scale) * f32::from_bits((exp + 112) << 23)
        }
    };
    let swizzle1 = |r: f32| match sel {
        0 => [r, 0.0, 0.0, 1.0],
        1 => [r, 0.0, 0.0, 0.0],
        2 => [r, 1.0, 1.0, 1.0],
        3 => [r, r, r, r],
        4 => [r, r, r, 0.0],
        5 => [r, r, r, 1.0],
        6 => [0.0, 0.0, 0.0, r],
        _ => [1.0, 1.0, 1.0, r],
    };
    let swizzle2 = |r: f32, g: f32| match sel {
        1 => [r, g, 0.0, 0.0],
        2 => [r, r, r, g],
        3 => [g, g, g, r],
        4 => [r, g, r, g],
        5 => [g, r, 0.0, 0.0],
        _ => [r, g, 0.0, 1.0],
    };
    let swizzle4 = |b0: f32, b1: f32, b2: f32, b3: f32| match sel {
        1 => [b2, b1, b0, b3],
        2 => [b3, b2, b1, b0],
        3 => [b1, b2, b3, b0],
        _ => [b0, b1, b2, b3],
    };
    Some(match base_format {
        // F16, S16, S8: one lane under SWIZZLE1.
        0x0b => swizzle1(half_to_f32(word16(0))),
        0x0a => swizzle1(snorm(word16(0) as i16 as i32, 32767)),
        0x01 => swizzle1(snorm(byte(0) as i8 as i32, 127)),
        // F16F16, S16S16, S8S8: two lanes under SWIZZLE2.
        0x11 => swizzle2(half_to_f32(word16(0)), half_to_f32(word16(1))),
        0x10 => swizzle2(
            snorm(word16(0) as i16 as i32, 32767),
            snorm(word16(1) as i16 as i32, 32767),
        ),
        0x08 => swizzle2(
            snorm(byte(0) as i8 as i32, 127),
            snorm(byte(1) as i8 as i32, 127),
        ),
        // F32, F32M by magnitude, S32: one lane.
        0x12 => swizzle1(f32::from_bits(word32)),
        0x13 => swizzle1(f32::from_bits(word32).abs()),
        0x18 => swizzle1((word32 as i32 as f64 / i32::MAX as f64).max(-1.0) as f32),
        // S5S5U6: signed 5-bit lanes over a 6-bit lane,
        // SWIZZLE3 BGR/RGB as the byte decode routes it.
        0x06 => {
            let w = word16(0) as u32;
            let s5 = |v: u32| {
                let s = if v & 0x10 != 0 { v as i32 - 32 } else { v as i32 };
                (s as f32 / 15.0).clamp(-1.0, 1.0)
            };
            let hi = s5((w >> 11) & 0x1f);
            let mid = s5((w >> 6) & 0x1f);
            let lo = (w & 0x3f) as f32 / 63.0;
            if sel == 1 {
                [hi, mid, lo, 1.0]
            } else {
                [lo, mid, hi, 1.0]
            }
        }
        // S8S8S8S8 and S16S16S16S16 under SWIZZLE4.
        0x0d => swizzle4(
            snorm(byte(0) as i8 as i32, 127),
            snorm(byte(1) as i8 as i32, 127),
            snorm(byte(2) as i8 as i32, 127),
            snorm(byte(3) as i8 as i32, 127),
        ),
        0x1d => swizzle4(
            snorm(word16(0) as i16 as i32, 32767),
            snorm(word16(1) as i16 as i32, 32767),
            snorm(word16(2) as i16 as i32, 32767),
            snorm(word16(3) as i16 as i32, 32767),
        ),
        // S8S8S8: opaque, selector 1 swaps the outer lanes.
        0x99 => {
            let lanes = [
                snorm(byte(0) as i8 as i32, 127),
                snorm(byte(1) as i8 as i32, 127),
                snorm(byte(2) as i8 as i32, 127),
            ];
            if sel == 1 {
                [lanes[2], lanes[1], lanes[0], 1.0]
            } else {
                [lanes[0], lanes[1], lanes[2], 1.0]
            }
        }
        // SE5M9M9M9 under its shared exponent, opaque.
        0x19 => {
            let scale = f32::from_bits(((word32 >> 27) + 103) << 23);
            let m = |sh: u32| ((word32 >> sh) & 0x1ff) as f32 * scale;
            if sel == 1 {
                [m(18), m(9), m(0), 1.0]
            } else {
                [m(0), m(9), m(18), 1.0]
            }
        }
        // F11F11F10, opaque, the 10-bit lane at the top.
        0x1a => {
            let c0 = small(word32 & 0x7ff, 6);
            let c1 = small((word32 >> 11) & 0x7ff, 6);
            let c2 = small((word32 >> 22) & 0x3ff, 5);
            if sel == 1 {
                [c2, c1, c0, 1.0]
            } else {
                [c0, c1, c2, 1.0]
            }
        }
        // U2F10F10F10 under a 2-bit unorm alpha.
        0x9a => {
            let ten = |sh: u32| small((word32 >> sh) & 0x3ff, 5);
            let a = ((word32 >> 30) & 0x3) as f32 / 3.0;
            if sel == 1 {
                [ten(20), ten(10), ten(0), a]
            } else {
                [ten(0), ten(10), ten(20), a]
            }
        }
        _ => return None,
    })
}


/// Which block family the GPU this process is using accepts.
/// `0` unknown, `1` BC, `2` none, `3` ETC2.
static BLOCK_COMPRESSION: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);


/// Record what the adapter can take, so the CPU side does not prepare work the GPU cannot use.
///
/// Set by [`wanted_features`] at device creation, which is before any texture is decoded.
pub fn set_block_family(f: BlockFamily) {
    let v = match f {
        BlockFamily::Bc => 1,
        BlockFamily::None => 2,
        BlockFamily::Etc2 => 3,
    };
    BLOCK_COMPRESSION.store(v, std::sync::atomic::Ordering::Relaxed);
}


/// Whether this device took `depth-clip-control`, so a pipeline may ask for `unclipped_depth`.
///
/// PowerVR CLAMPS depth where an immediate-mode rasteriser CLIPS: a primitive that runs past the
/// near or far plane is drawn AT that plane rather than thrown away. Vulkan offers that only
/// through this optional feature, and the clip fixup used to imitate it in the vertex stage
/// instead - which is what [`ZFix::Viewport`] documents and what a per-vertex clamp cannot do
/// (see there).
pub static UNCLIPPED_DEPTH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);


/// Record whether the device took `depth-clip-control`. Set by [`wanted_features`], which runs
/// before any pipeline is built.
pub fn set_unclipped_depth(yes: bool) {
    UNCLIPPED_DEPTH.store(yes, std::sync::atomic::Ordering::Relaxed);
}


/// The block family to encode for.
///
/// UNKNOWN answers `Bc` for the same reason [`block_compression_available`] answers `true`: the
/// caller is a cache-filling path where guessing wrong costs one texture's bytes, and the upload
/// asks the real device before it uses any of it.
pub fn block_family() -> BlockFamily {
    match BLOCK_COMPRESSION.load(std::sync::atomic::Ordering::Relaxed) {
        2 => BlockFamily::None,
        3 => BlockFamily::Etc2,
        _ => BlockFamily::Bc,
    }
}


/// Whether it is worth building a [`CompressedUpload`] at all.
///
/// # This exists so a device WITHOUT BC pays nothing for a feature it cannot use
/// The compressed source is built on the texture decode path, in the runtime, which has no
/// device and cannot ask. Without this it would de-swizzle and copy every BC texture's blocks
/// on every engine, and hold them in the decode cache for the life of the run, purely so the
/// uploader could decline them - and the engine that would pay for that is a phone whose GPU
/// exposes ASTC and ETC2 but not BC, i.e. exactly the device this whole line of work is for.
///
/// UNKNOWN reads as available: the only caller is a cache-filling path where being wrong costs
/// one texture's worth of bytes, while being wrong the other way would permanently disable the
/// passthrough on any engine that sets this late. The upload itself never trusts this - it asks
/// the real device (see `GxpLive::bc_supported`).
pub fn block_compression_available() -> bool {
    BLOCK_COMPRESSION.load(std::sync::atomic::Ordering::Relaxed) != 2
}


/// The last complete frame's uploaded texture working set, in bytes. `0` before the first frame.
pub static LAST_WORKING_SET: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);


/// Is the texture working set close enough to its budget that spending CPU to shrink it is still
/// worth something?
///
/// # Compression is a means, and this is the end it serves
/// Re-encoding a texture exists to make a frame's textures FIT. Once they fit with room to spare,
/// further compression buys memory nobody needs at a CPU cost this device cannot afford - and it
/// is the one resource it has least of. MEASURED on the target phone after the PVRTC transcode
/// landed: the race frame's working set fell from **256 MB against a 256 MB budget** to **82 MB**,
/// at which point the remaining BC textures could have been left alone entirely.
///
/// Two-thirds rather than the whole budget, because the answer has to be given BEFORE the work:
/// a texture skipped at 90% would be wanted again the moment the next screen loaded, and a
/// control that only reacts at the limit oscillates across it.
/// The most texture a game can have resident on the console, in MiB, and this renderer's default
/// cache budget: `ScePhyMemPartGame` (256) + the +109 MiB mode (109) + `ScePhyMemPartGameCdram`
/// (112). Spelled as its three partitions so it cannot quietly become a round number somebody
/// liked - the previous value was fitted to one title's MENU and cost a race 83% re-decodes on
/// the target device. See `gxm::GxpLive::views` for the full derivation.
///
/// AT FILE SCOPE ON PURPOSE. It used to live inside `mod gxm`, which is `#[cfg(feature =
/// "gpu")]`, so `texture_budget_pressure` - which is not - could not reach it and carried its own
/// `unwrap_or(256)` instead. That is how the two disagreed by 221 MiB while a comment said they
/// could not.
pub const GAME_RESIDENT_CEILING_MB: usize = 256 + 109 + 112;


/// The texture-cache budget in bytes: [`GAME_RESIDENT_CEILING_MB`] unless
/// `VITARS_TEX_CACHE_MB` overrides it. Read once.
///
/// The ONE reader of that knob. Every consumer - the uploader's eviction, the pressure signal
/// above, the over-budget report - must call this rather than re-derive it.
pub fn tex_cache_budget_bytes() -> usize {
    use std::sync::OnceLock;
    static CELL: OnceLock<usize> = OnceLock::new();
    let base = *CELL.get_or_init(|| {
        crate::knobs::var("VITARS_TEX_CACHE_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(GAME_RESIDENT_CEILING_MB)
            * 1024
            * 1024
    });
    // AND SCALED TO THE DEVICE. The default above is the CONSOLE's resident ceiling, which
    // is the right number for what a title can ask for and says nothing about what the machine
    // running the emulator has. MEASURED on a 48,000-frame browser session: this cache alone held
    // **476 MB** against a one-frame working set of 106 MB, inside a renderer process at 1.53 GB.
    // A desktop reports the specification's 8 GB cap and is unchanged; a 4 GB phone halves it.
    // See [`crate::knobs::memory_scale`], and note that per-entry eviction (which this cache
    // already had, and which the rest now have too) is what makes a smaller budget cost
    // re-decodes of the coldest entries instead of a cliff.
    crate::knobs::scale_budget(base)
}


/// How many draws the poison list has cost this frame, since the last call, and reset.
pub fn take_poisoned_draws() -> u32 {
    POISONED_DRAWS.swap(0, std::sync::atomic::Ordering::Relaxed)
}


pub static POISONED_DRAWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);


pub fn texture_budget_pressure() -> bool {
    let ws = LAST_WORKING_SET.load(std::sync::atomic::Ordering::Relaxed);
    // Unknown (no frame finished yet) counts as PRESSURE: the first frames of a screen are
    // exactly when the working set is being built, and guessing "plenty of room" there would
    // skip the compression that stops the budget being blown in the first place.
    // THE SAME FUNCTION the uploader enforces, not a second copy of its arithmetic.
    //
    // This used to re-read the knob here with its own `unwrap_or(256)` while
    // `gxm::tex_cache_budget_bytes` defaulted to the console's 477 MiB ceiling - so the comment
    // that used to sit here, "read the same way, so the two cannot disagree about what tight
    // means", was false, and they disagreed by 221 MiB. Pressure therefore declared itself at
    // 171 MiB where the uploader's own threshold is 318, and every screen spent its first frames
    // transcoding textures to save memory that was not short. Setting `VITARS_TEX_CACHE_MB`
    // hid it, because that moves BOTH readers at once - which is exactly how a duplicated
    // default stays invisible.
    let budget = tex_cache_budget_bytes();
    ws == 0 || ws * 3 >= budget * 2
}


/// The decoded texels of a [`GxmTexture`] - produced the FIRST time something reads them, and
/// never produced at all when nothing does.
///
/// # THE DECODE WAS UNCONDITIONAL, AND THE PATH THAT SHIPS THROWS IT AWAY
/// Every bound texture was expanded to RGBA8 the moment it was captured, and the result was
/// then held for the life of the run in the decode cache. That is exactly right for the
/// fixed-function renderer, which samples those bytes. It is pure waste for the configuration
/// this project actually ships: the recompiler path hands the GPU the guest's own compressed
/// BLOCKS ([`CompressedUpload`]), so `upload_gxp_texture` returns before it ever looks at
/// `rgba`, and the expansion is a PVRTC or BC decode of the whole image whose only consumer is
/// the allocator that frees it.
///
/// It cost twice over. Once in CPU - the decode is the single most expensive thing a screen
/// transition does, and it ran for textures whose blocks were about to be handed over untouched.
/// And once in MEMORY - eight bytes of RGBA8 per byte of guest texture, resident in the decode
/// cache, which is what pushed a phone's working set past its budget and started the eviction
/// thrash that the compressed upload had just been written to prevent. A transcode paid it
/// TWICE: `transcoded_source` decodes each level itself, so the eager decode was a second,
/// discarded copy of level 0.
///
/// Laziness rather than a flag, deliberately: every consumer that genuinely needs texels
/// (the software rasterizer, the fixed-function upload, the vertex-texture clip probe, the
/// diagnostics) keeps working unchanged and simply pays for what it reads. There is no
/// configuration in which this returns different bytes from the eager decode - it returns the
/// same bytes, or nobody asks.
pub struct Texels(std::sync::Arc<TexelsInner>);

/// Lazy decodes actually forced by a read, cumulative.
/// Differenced around a chain, it names decode work the
/// plan paid for textures a cache identity already held.
static FORCED_DECODES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// [`FORCED_DECODES`] so far.
pub fn forced_decodes_total() -> u64 {
    FORCED_DECODES.load(std::sync::atomic::Ordering::Relaxed)
}

/// How one texture identity was settled by the snapshot
/// layer: reclaimed from remembered contents, or minted
/// fresh, and why a mint was needed. The runtime notes
/// these here, on the seam both sides already share, so
/// the renderer's chain line can difference them per
/// chain; neither side depends on the other for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureIdentityEvent {
    /// An evicted or cycled snapshot's contents returned
    /// and reclaimed their identity by content hash.
    SnapshotRestored,
    /// A paletted expansion's exact inputs returned and
    /// reclaimed their identity.
    PaletteRestored,
    /// Minted for a range with no remembered contents:
    /// a first read, or a history already shed.
    MintedNoHistory,
    /// Minted for new contents at a range whose earlier
    /// contents are remembered but did not match.
    MintedHistoryMiss,
    /// Minted over a resident snapshot whose contents
    /// changed to something never held at that range.
    MintedReplaced,
    /// Minted for a paletted expansion whose exact inputs
    /// are not remembered.
    PaletteMinted,
}

/// Cumulative [`TextureIdentityEvent`] counts, plus the
/// snapshot bytes hashed to settle them. A restored
/// identity is a decode and an upload downstream caches
/// did not repeat; a mint is one they may have to. Split
/// this way, a chain whose texture misses are all new
/// says whether identities are being reclaimed at all,
/// and which mint reason is defeating the reclaim.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureIdentityCounts {
    pub snapshot_restored: u64,
    pub palette_restored: u64,
    pub minted_no_history: u64,
    pub minted_history_miss: u64,
    pub minted_replaced: u64,
    pub palette_minted: u64,
    /// Bytes run through the snapshot content hash, for
    /// recording a departing identity and for proving a
    /// returning one alike.
    pub hashed_bytes: u64,
}

impl TextureIdentityCounts {
    pub fn note(&mut self, event: TextureIdentityEvent) {
        let count = match event {
            TextureIdentityEvent::SnapshotRestored => &mut self.snapshot_restored,
            TextureIdentityEvent::PaletteRestored => &mut self.palette_restored,
            TextureIdentityEvent::MintedNoHistory => &mut self.minted_no_history,
            TextureIdentityEvent::MintedHistoryMiss => &mut self.minted_history_miss,
            TextureIdentityEvent::MintedReplaced => &mut self.minted_replaced,
            TextureIdentityEvent::PaletteMinted => &mut self.palette_minted,
        };
        *count += 1;
    }

    /// The counts since `earlier`, saturating: a baseline
    /// from a previous session must not underflow.
    pub fn since(self, earlier: Self) -> Self {
        Self {
            snapshot_restored: self.snapshot_restored.saturating_sub(earlier.snapshot_restored),
            palette_restored: self.palette_restored.saturating_sub(earlier.palette_restored),
            minted_no_history: self.minted_no_history.saturating_sub(earlier.minted_no_history),
            minted_history_miss: self
                .minted_history_miss
                .saturating_sub(earlier.minted_history_miss),
            minted_replaced: self.minted_replaced.saturating_sub(earlier.minted_replaced),
            palette_minted: self.palette_minted.saturating_sub(earlier.palette_minted),
            hashed_bytes: self.hashed_bytes.saturating_sub(earlier.hashed_bytes),
        }
    }

    pub fn add(&mut self, other: Self) {
        self.snapshot_restored += other.snapshot_restored;
        self.palette_restored += other.palette_restored;
        self.minted_no_history += other.minted_no_history;
        self.minted_history_miss += other.minted_history_miss;
        self.minted_replaced += other.minted_replaced;
        self.palette_minted += other.palette_minted;
        self.hashed_bytes += other.hashed_bytes;
    }
}

static IDENTITY_SNAPSHOT_RESTORED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static IDENTITY_PALETTE_RESTORED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static IDENTITY_MINTED_NO_HISTORY: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static IDENTITY_MINTED_HISTORY_MISS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static IDENTITY_MINTED_REPLACED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static IDENTITY_PALETTE_MINTED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static IDENTITY_HASHED_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Note one settled texture identity; see
/// [`TextureIdentityCounts`].
pub fn note_texture_identity(event: TextureIdentityEvent) {
    use std::sync::atomic::Ordering::Relaxed;
    let count = match event {
        TextureIdentityEvent::SnapshotRestored => &IDENTITY_SNAPSHOT_RESTORED,
        TextureIdentityEvent::PaletteRestored => &IDENTITY_PALETTE_RESTORED,
        TextureIdentityEvent::MintedNoHistory => &IDENTITY_MINTED_NO_HISTORY,
        TextureIdentityEvent::MintedHistoryMiss => &IDENTITY_MINTED_HISTORY_MISS,
        TextureIdentityEvent::MintedReplaced => &IDENTITY_MINTED_REPLACED,
        TextureIdentityEvent::PaletteMinted => &IDENTITY_PALETTE_MINTED,
    };
    count.fetch_add(1, Relaxed);
}

/// Note snapshot bytes hashed to settle an identity.
pub fn note_texture_identity_hashed(bytes: usize) {
    IDENTITY_HASHED_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
}

/// The cumulative identity counts so far.
pub fn texture_identity_counts() -> TextureIdentityCounts {
    use std::sync::atomic::Ordering::Relaxed;
    TextureIdentityCounts {
        snapshot_restored: IDENTITY_SNAPSHOT_RESTORED.load(Relaxed),
        palette_restored: IDENTITY_PALETTE_RESTORED.load(Relaxed),
        minted_no_history: IDENTITY_MINTED_NO_HISTORY.load(Relaxed),
        minted_history_miss: IDENTITY_MINTED_HISTORY_MISS.load(Relaxed),
        minted_replaced: IDENTITY_MINTED_REPLACED.load(Relaxed),
        palette_minted: IDENTITY_PALETTE_MINTED.load(Relaxed),
        hashed_bytes: IDENTITY_HASHED_BYTES.load(Relaxed),
    }
}


struct TexelsInner {
    ready: std::sync::OnceLock<Vec<u8>>,
    /// The decode itself. `None` is an already-materialised buffer (see [`Texels::ready`]).
    make: Option<Box<dyn Fn() -> Vec<u8> + Send + Sync>>,
    /// The builder's decode identity, when it minted one: two
    /// decodes of the one guest texture carry the same identity
    /// even after the first was evicted and rebuilt, so a cache
    /// can prove equality without comparing every byte. Zero
    /// names no identity.
    decode_id: u64,
}

impl Texels {
    /// Texels that already exist. No decode is deferred and [`Texels::resident`] is true from
    /// the start.
    pub fn ready(v: Vec<u8>) -> Self {
        let cell = std::sync::OnceLock::new();
        let _ = cell.set(v);
        Texels(std::sync::Arc::new(TexelsInner { ready: cell, make: None,
            decode_id: 0,
        }))
    }

    /// Texels that will be produced by `f` if anything reads them. `f` runs AT MOST once, and
    /// every clone of this handle shares the one result.
    pub fn lazy(f: impl Fn() -> Vec<u8> + Send + Sync + 'static) -> Self {
        Self::lazy_with_id(0, f)
    }

    /// [`Texels::lazy`] carrying the builder's decode identity.
    pub fn lazy_with_id(decode_id: u64, f: impl Fn() -> Vec<u8> + Send + Sync + 'static) -> Self {
        Texels(std::sync::Arc::new(TexelsInner {
            ready: std::sync::OnceLock::new(),
            make: Some(Box::new(f)),
            decode_id,
        }))
    }

    /// Have these texels actually been produced? Used by accounting that must not FORCE the
    /// decode just to price it - reading `len()` there would defeat the whole mechanism.
    pub fn resident(&self) -> bool {
        self.0.ready.get().is_some()
    }

    /// Bytes currently held, WITHOUT forcing the decode: 0 while it has not run.
    pub fn resident_len(&self) -> usize {
        self.0.ready.get().map_or(0, |v| v.len())
    }

    /// The decoded bytes if they already exist, without
    /// forcing the decode: a content compare against a
    /// held decode reads these instead of keeping a second
    /// copy of the same immutable bytes beside the handle.
    pub fn resident_bytes(&self) -> Option<&[u8]> {
        self.0.ready.get().map(Vec::as_slice)
    }

    /// Whether both handles name the one decode: the bytes are
    /// immutable once produced, so identity proves equality
    /// without comparing a whole texture.
    pub fn has_decode_id(&self) -> bool { self.0.decode_id != 0 }

    pub fn same_decode(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
            || (self.0.decode_id != 0 && self.0.decode_id == other.0.decode_id)
    }

    /// The builder's decode identity, zero for none: a
    /// cache that keeps only this can still prove a
    /// rebuilt decode is the one it uploaded, without
    /// pinning the decoded bytes beside the GPU image.
    pub fn decode_id(&self) -> u64 {
        self.0.decode_id
    }

    /// A handle that names this decode without keeping
    /// its bytes alive: the decode cache's own budget
    /// decides how long the CPU copy stays, and a
    /// retained GPU image must not silently extend it.
    pub fn downgrade(&self) -> TexelsWeak {
        TexelsWeak(std::sync::Arc::downgrade(&self.0))
    }
}

/// [`Texels::downgrade`]: upgrades while some owner
/// still holds the decode, and answers nothing after.
#[derive(Clone)]
pub struct TexelsWeak(std::sync::Weak<TexelsInner>);

impl TexelsWeak {
    pub fn upgrade(&self) -> Option<Texels> {
        self.0.upgrade().map(Texels)
    }
}

impl std::ops::Deref for Texels {
    type Target = Vec<u8>;

    /// Reading the texels IS the decode. Every existing `t.rgba.len()` / `&t.rgba` /
    /// `t.rgba.get(..)` call site keeps its meaning; what changes is when the work happens.
    fn deref(&self) -> &Vec<u8> {
        self.0.ready.get_or_init(|| match &self.0.make {
            Some(f) => {
                FORCED_DECODES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                f()
            }
            // Unreachable: `ready` sets the cell, `lazy` sets `make`. An empty buffer is the
            // only honest answer that is not a panic inside a `Deref`.
            None => Vec::new(),
        })
    }
}

impl Clone for Texels {
    fn clone(&self) -> Self {
        Texels(self.0.clone())
    }
}

impl std::fmt::Debug for Texels {
    /// Deliberately does NOT force the decode. A `{:?}` of a texture is a diagnostic, and a
    /// diagnostic that performs the expensive work it is reporting on is an instrument whose
    /// failure imitates its subject.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.ready.get() {
            Some(v) => write!(f, "Texels({} bytes)", v.len()),
            None => write!(f, "Texels(not decoded)"),
        }
    }
}

/// The guest's own decoded mip levels below level 0, when
/// the snapshot held them: `texels` is layer-major (every
/// level of face 0 from level 1 down, then face 1), in
/// the same seam as [`GxmTexture::rgba`], produced on
/// first read. `levels` counts level 0, so it names the
/// whole chain the guest authored, never past the
/// declaration in [`GxmTexture::levels`].
#[derive(Clone, Debug)]
pub struct GuestMips {
    pub levels: u32,
    /// Decoded byte count of `texels`, known from the
    /// shape alone so a planner can judge the chain
    /// without forcing the decode on a cache hit.
    pub bytes: usize,
    pub texels: Texels,
}

#[derive(Clone, Debug)]
pub struct GxmTexture {
    pub key: u64,
    /// Guest address of the texture's pixel data. Identity, not content: a title that
    /// renders a pass into an offscreen buffer and samples it in a later pass binds a
    /// texture whose data pointer IS that pass's colour surface, and the guest bytes
    /// behind it are stale (the GPU wrote the real pixels, not the guest). The renderer
    /// matches this against the render targets it has drawn this frame and binds the
    /// rendered texture instead - see `the Vulkan renderer`.
    pub data_addr: u32,
    pub width: u32,
    pub height: u32,
    /// Number of `width x height` images `rgba` holds back to back: 1 normally, 6 for a
    /// cube map (in +X, -X, +Y, -Y, +Z, -Z order, which is Vulkan's array-layer order).
    pub faces: u32,
    /// The decoded texels, in the layout [`Self::texel`] names - produced on first READ, so a
    /// texture the GPU takes compressed is never expanded at all. See [`Texels`].
    pub rgba: Texels,
    /// Which layout `rgba` is in - four bytes a texel, or four HALVES a texel.
    ///
    /// # Why this seam is not always RGBA8
    /// It was, and for an IMAGE that is a defensible trade. It is not defensible for a texture
    /// whose texels are DATA, and the guest's 64-bit half-float formats are how a title stores
    /// data in a texture. Crushing a 16-bit lane to 8 bits leaves 256 distinct values per
    /// channel, and if those values are coordinates rather than colours, 256 is the number of
    /// distinct places the shader can address.
    ///
    /// MEASURED: this title's campaign map draws its labels through a "vector canvas" - a
    /// 512x128 `F16F16F16F16` (base format `0x1b`) lookup texture, sampled BY THE VERTEX
    /// PROGRAM, whose R and G lanes are each glyph's origin in a 2048x2048 atlas. Through an
    /// 8-bit seam one step of that origin is 2048/255 = 8 texels, so every glyph snapped to an
    /// 8-texel grid and the label rendered as skewed fragments. No amount of shader or sampler
    /// work could have fixed it: the information was gone at decode.
    pub texel: TexelSeam,
    /// The `SceGxmTextureFormat` base format and channel swizzle `rgba` was decoded THROUGH.
    /// Diagnostic only - the pixels are already RGBA8 by the time the renderer sees them - but
    /// it is the one fact that separates "this channel is genuinely zero in the asset" from "we
    /// decoded the asset through the wrong layout", and those need opposite fixes.
    pub base_format: u32,
    pub swizzle: u32,
    /// WHETHER THE GUEST'S OWN BYTES AT [`Self::data_addr`] ARE ALL ZERO, as snapshotted at
    /// bind time.
    ///
    /// This is the witness that tells a LIVE render target being sampled from a RECYCLED
    /// allocation, and it is the only one that does. A target's pixels live on the GPU, so its
    /// guest memory reads empty [[vitars-a-render-target-reads-empty-in-guest-memory]]; a
    /// texture the guest allocated over a freed target has the guest's real bytes in it. Both
    /// bind a descriptor whose extent can disagree with the target's, so the extent alone cannot
    /// separate them - see `encode_chain`'s `rtt_alias_block`.
    ///
    /// Computed where the bytes already are (the capture's snapshot) rather than here: the
    /// renderer holds only [`Self::rgba`], which is produced lazily and on purpose, and forcing
    /// a decode to answer this would expand every texture the GPU was about to take compressed.
    pub guest_bytes_unwritten: bool,
    /// Bytes per row of the guest's texture memory (its STRIDE), 0 when unknown. What says
    /// whether a texture whose address lies inside a render target is a SUB-RECTANGLE of it
    /// (the same row pitch) or a reinterpretation of its memory (another pitch) - see the
    /// sub-rectangle rule in `encode_pass`.
    pub row_bytes: u32,
    /// Guest minification and magnification filters, kept separate as GXM sets
    /// them (`SceGxmTextureFilter` LINEAR == 1, POINT == 0).
    pub min_filter_linear: bool,
    pub mag_filter_linear: bool,
    /// The guest's `SceGxmTextureAddrMode` for U and V
    /// (`sceGxmTextureSet{U,V}AddrMode`, 0 = REPEAT). The recompiled path used to hardcode
    /// REPEAT for every sampler, which is invisible while every coordinate stays inside
    /// [0,1] and catastrophic the moment one does not: a full-screen pass reading one texel
    /// past the edge wraps to the OPPOSITE edge instead of clamping, and a title's composite
    /// showed the world tiled diagonally across the display rather than clipped.
    pub addr_mode_u: u32,
    pub addr_mode_v: u32,
    /// The finest mip level the guest lets this texture be sampled at (`sceGxmTextureSetLodMin`):
    /// a whole-level lower clamp on the LOD, after the bias - the sampler's `lod_min_clamp`. A
    /// depth-of-field layer sampled with it pinned to a blurry level reads as rows of sharp
    /// copies when it is dropped.
    pub lod_min: u32,
    /// The guest set `sceGxmTextureSetGammaMode` on this texture, so the hardware sampler
    /// sRGB-DECODES every texel it fetches. Uploading through an sRGB texture format does the
    /// same decode in the same place, before filtering.
    ///
    /// The counterpart of [`RttTarget::gamma`], which is the write half of the same state.
    pub gamma: bool,
    /// Mip levels the GUEST'S texture declares, counting level 0, and whether it asked the
    /// hardware to FILTER between them (`sceGxmTextureSetMipFilter`, 0 = disabled).
    ///
    /// The DECLARATION, never how much of the chain was snapshotted: a short snapshot
    /// read can cut the held chain to level 0 while the declaration stands. `rgba` is
    /// level 0, [`Self::guest_mips`] the decoded levels below it, and `compressed`
    /// carries its own level count.
    ///
    /// # These are carried so `mips_for_texture` can READ the guest instead of guessing
    /// The decoded path builds a chain for every RGBA8 texture the guest declared levels
    /// for, from the guest's own levels where the snapshot held them and generated from
    /// level 0 where it did not: without a chain a minified surface is point-sampled from
    /// the full-size image and a distant road reads as white speckle
    /// ([[vitars-textures-need-mips]]).
    ///
    /// It is wrong for a texture the guest gave ONE level and told the hardware not to filter
    /// between levels - that is a surface the DEVICE samples from its base level alone, so a
    /// generated chain is filtering the Vita never did. The compressed passthrough already
    /// applies exactly this rule and says so in as many words ("what would be lost is a chain we
    /// invented, which the Vita never had"); the decoded path could not, because these two facts
    /// stopped at the runtime and never reached here.
    ///
    /// MEASURED on a golf title's character select: the 1024x512 system-font atlas at `0x8f8b4c00`
    /// is written by the guest at one level, and the club-bar label minifies it several times
    /// over - with an invented chain that is a soft grey smear where the device draws small
    /// sharp text.
    pub levels: u32,
    pub mip_filter: u32,
    /// The guest's own block-compressed bytes, when this texture may be handed to the GPU
    /// WITHOUT being decoded - see [`CompressedUpload`]. `None` is the ordinary case and
    /// costs nothing: `rgba` is still the decode, and the uploader uses it.
    pub compressed: Option<CompressedUpload>,
    /// The guest's own bytes and layout when this texture's whole decode is a PERMUTATION and
    /// the GPU can do it - see [`GpuRawExpand`]. `None` is the ordinary case and costs nothing:
    /// `rgba` is still the decode and the uploader uses it.
    pub raw: Option<GpuRawExpand>,
    /// The guest's own 4:2:0 planes, when this texture is a decoded VIDEO frame.
    ///
    /// Carried instead of relying on `rgba` because that decode is the thing worth avoiding:
    /// a video frame changes every frame, so its conversion is paid per frame, and doing it
    /// on the GPU also shrinks what crosses to the driver from RGBA to the guest's own 4:2:0
    /// bytes. `rgba` remains the fallback and produces the same picture.
    pub planar_yuv: Option<PlanarYuvSource>,
    /// The guest-authored levels below level 0, decoded.
    /// `None` where the snapshot held level 0 alone (its
    /// read came up short, or the texture declares one
    /// level): the uploader then generates the declared
    /// chain from level 0, as it always has. Where this
    /// is present the hardware samples these texels, so
    /// generating over them would sample a chain the
    /// guest never wrote.
    pub guest_mips: Option<GuestMips>,
}


impl GxmTexture {
    /// Whether guest rows stand in the identity linear
    /// layout a row reconstruction may walk: no raw
    /// payload names another layout, or its payload is
    /// an uncompressed linear level at this descriptor's
    /// own extent and pitch. A swizzled or block payload
    /// permutes texels, so its rows spell no identity.
    pub fn raw_identity_layout(&self) -> bool {
        let Some(raw) = &self.raw else { return true };
        raw.codec.is_none()
            && raw.width == self.width
            && raw.height == self.height
            && raw.src_levels.first().is_some_and(|level| {
                level.byte_offset == 0
                    && level.width == self.width
                    && level.height == self.height
                    && (self.row_bytes == 0
                        || level.blocks_x.saturating_mul(4) == self.row_bytes)
            })
            && raw.src_levels.iter().all(|level| !level.swizzled)
    }

    /// Sampler-cache key bits: bit 0 minification LINEAR, bit 1 magnification LINEAR.
    pub fn filter_bits(&self) -> u8 {
        self.min_filter_linear as u8 | (self.mag_filter_linear as u8) << 1
    }
}

/// The guest's bytes and layout for a two-plane 4:2:0 texture - see [`GxmTexture::planar_yuv`].
#[derive(Clone, Debug)]
pub struct PlanarYuvSource {
    pub width: u32,
    pub height: u32,
    pub luma_stride: u32,
    pub chroma_stride: u32,
    pub chroma_offset: u32,
    pub swap_chroma: bool,
    /// The `SceGxmYuvProfile` (0..3) the context had for the texture's conversion slot.
    pub profile: u32,
    pub data: std::sync::Arc<[u8]>,
}


/// A block-compressed format Vulkan can be handed directly, and which of the guest's base
/// formats it IS.
///
/// The guest's `UBC1`/`UBC2`/`UBC3` (base formats `0x85`/`0x86`/`0x87`) are BC1/BC2/BC3 - the
/// same blocks, the same 4x4 geometry, the same bits. Nothing is transcoded here; the only
/// work between guest memory and the GPU is undoing the Morton BLOCK order on a swizzled
/// texture, which is a permutation of whole blocks and touches no bit inside one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockFormat {
    Bc1,
    Bc2,
    Bc3,
    /// ETC2 RGB8: 4 bits per texel, alpha discarded. The rate the guest's PVRTC was stored at.
    Etc2Rgb8,
    /// ETC2 RGBA8: the 64-bit EAC alpha block followed by the 64-bit colour block, 8 bpp.
    Etc2Rgba8,
}

impl BlockFormat {
    /// Bytes in one 4x4 block.
    pub fn block_bytes(self) -> u32 {
        match self {
            BlockFormat::Bc1 | BlockFormat::Etc2Rgb8 => 8,
            BlockFormat::Bc2 | BlockFormat::Bc3 | BlockFormat::Etc2Rgba8 => 16,
        }
    }

    /// The adapter feature this format needs.
    pub fn family(self) -> BlockFamily {
        match self {
            BlockFormat::Bc1 | BlockFormat::Bc2 | BlockFormat::Bc3 => BlockFamily::Bc,
            BlockFormat::Etc2Rgb8 | BlockFormat::Etc2Rgba8 => BlockFamily::Etc2,
        }
    }
}


/// Which family of block-compressed formats the GPU in use accepts.
///
/// # This is not a boolean, and treating it as one is what made the whole feature desktop-only
/// The first version of this recorded "does the adapter take BC". Every desktop said yes and the
/// device this work exists for said no, so the phone kept decoding every compressed texture to
/// RGBA8 at 4-8x - a 354 MB working set against a 256 MB budget - while the desktop reported a
/// 274 -> 57 MB win. The fact that decides the whole feature is WHICH family, not whether.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockFamily {
    None,
    Bc,
    Etc2,
}


/// The guest's compressed bytes, relaid into the order a Vulkan upload wants.
///
/// # Why this exists rather than a flag on the decode
/// A race frame of one retail title needs 260 MB of texture against a 256 MB budget, and the
/// reason is not the number of textures - it is that every compressed format is CPU-decoded to
/// RGBA8 on the way in. Past the budget the allocation fails on a phone and the draw comes out
/// WHITE, which is exactly the reported symptom, on exactly the screens that carry big
/// textures. Handing the blocks over unchanged removes the expansion instead of managing it.
#[derive(Clone, Debug)]
pub struct CompressedUpload {
    pub format: BlockFormat,
    /// The dimensions `data` actually describes.
    ///
    /// # THESE ARE ALWAYS THE GUEST'S OWN SIZE TODAY, AND THAT IS A RULE, NOT A COINCIDENCE
    /// This field once carried a TIERED transcode: build the first version of a texture from the
    /// guest's small mip levels and replace it with larger tiers over the following frames, so a
    /// screen transition went soft for a moment instead of freezing. **That mechanism is
    /// DELETED** - it is the progressive-residency trade written up in
    /// [[vitars-never-trade-quality]], where the device never got past 128 texels a side and a
    /// 2048x2048 atlas rendered at a sixteenth of its resolution per axis for a whole run.
    ///
    /// The field stays because it is what the uploader must declare the texture at, and because
    /// declaring `t.width`/`t.height` over a smaller buffer is a validation error at best and a
    /// read past the buffer at worst. Anything that ever makes these differ from the guest's own
    /// size is shipping a lower-resolution picture and needs the argument that goes with that.
    pub width: u32,
    pub height: u32,
    /// The blocks themselves, or the instructions for the GPU to make them. See [`CompressedData`].
    pub data: CompressedData,
    /// Mip levels `data` holds per face, counting level 0. These are the GUEST'S levels: there
    /// is no box filter for a compressed block, so a passthrough either carries the chain the
    /// hardware itself samples or ships level 0 alone, and level-0-alone is the "distant road
    /// reads as white speckle" failure ([[vitars-textures-need-mips]]).
    pub levels: u32,
    /// True if these blocks were RE-ENCODED from decoded texels rather than being the guest's
    /// own - a second lossy step, not a handover.
    ///
    /// # Carried, not inferred from the format
    /// The first version of the working-set report worked this out from the guest base format:
    /// PVRTC has no Vulkan format, so PVRTC + compressed must mean transcoded. That held until
    /// a refused UBC2 texture started going through the transcode too, at which point the one
    /// report anyone reads to find out where the megabytes went described 45 MB of re-encoded
    /// blocks as "guest blocks, guest mips". A provenance that can be inferred today is a
    /// provenance that will be wrong later.
    pub transcoded: bool,
}

impl CompressedUpload {
    /// Bytes this upload will occupy on the GPU, whichever side produced them.
    ///
    /// A GPU-built chain is priced from its geometry rather than from a buffer, because the
    /// buffer does not exist yet on the CPU side and never will - which is the entire point.
    /// The CPU-built blocks, or `None` when the GPU will build them.
    ///
    /// Every caller of this is asserting something about the BYTES, which only exist on the CPU
    /// path. A GPU plan has no bytes to assert about by construction - that is what it is for -
    /// so the `Option` is the honest signature rather than an empty slice that would let a test
    /// pass by measuring nothing.
    pub fn cpu_bytes(&self) -> Option<&[u8]> {
        match &self.data {
            CompressedData::Cpu(v) => Some(v),
            CompressedData::Gpu(_) => None,
        }
    }

    pub fn byte_len(&self) -> usize {
        match &self.data {
            CompressedData::Cpu(v) => v.len(),
            CompressedData::Gpu(_) => {
                let bb = self.format.block_bytes() as usize;
                (0..self.levels)
                    .map(|l| {
                        let w = (self.width >> l).max(1);
                        let h = (self.height >> l).max(1);
                        (w.div_ceil(4) * h.div_ceil(4)) as usize * bb
                    })
                    .sum()
            }
        }
    }
}


/// Where a [`CompressedUpload`]'s blocks come from.
///
/// # THE ENCODER IS THE MOST EXPENSIVE THING THIS EMULATOR DOES, AND IT RAN ON THE IDLE SIDE
/// A screen transition on the target device binds a hundred textures at once, every one of them
/// PVRTC, which no Vulkan adapter can be handed compressed. Each has to be decoded and re-encoded,
/// and the device's CPU encoder runs at about 1 Mtexel/s - so a single 1024x1024 atlas with its
/// chain is well over a second of frozen guest, and a transition frame MEASURED at
/// **BUILD 21,182 ms**. Over the same frame the GPU was doing essentially nothing: `pass 3.3 ms`
/// against 128 ms of CPU.
///
/// Block encoding is embarrassingly parallel over independent 4x4 blocks and needs no guest state
/// at all, so it belongs on the processor that is idle. [`CompressedData::Gpu`] carries the guest's
/// own bytes and a description of how to read them; the decode, the mip chain and the block encode
/// then happen in compute shaders and the result is copied straight into the compressed texture.
/// **Nothing crosses back to the CPU**, so there is no stall to schedule around and no readback.
///
/// It is not a quality trade in either direction: the GPU runs the same algorithm over the same
/// texels at the guest's own resolution. `gpu_etc2_matches_the_cpu_encoder` is what says so,
/// against the CPU encoder this replaces, over the same corpus its own error ceilings are written
/// from.
#[derive(Clone, Debug)]
pub enum CompressedData {
    /// Blocks already built on the CPU: level 0 first, then each smaller level, block-packed with
    /// no row padding, layer-major over the texture's faces - which is precisely what
    /// `TextureDataOrder::LayerMajor` reads, level by level, at each level's block-rounded
    /// PHYSICAL size.
    Cpu(std::sync::Arc<Vec<u8>>),
    /// The guest's raw bytes, to be decoded, mipped and encoded on the GPU.
    Gpu(GpuTranscode),
}


/// Everything the GPU needs to build a texture's blocks from the guest's own bytes.
///
/// The layout arithmetic (which level starts where, how many blocks, Morton or linear) is done
/// ONCE on the CPU, where `level_layout` and `morton_index` already live and are already tested,
/// and handed over as a table. A second implementation of that addressing in WGSL is exactly the
/// kind of duplicate that drifts, and its failure mode is a texture that decodes plausibly out of
/// the wrong bytes.
#[derive(Clone, Debug)]
pub struct GpuTranscode {
    /// The guest's pixel bytes for face 0. Single-face only - a cube map's six chains are not
    /// established, and the CPU path refuses them for the same reason.
    pub src: std::sync::Arc<[u8]>,
    /// How to read `src`.
    pub codec: SourceCodec,
    /// Texel dimensions of level 0.
    pub width: u32,
    pub height: u32,
    /// Levels the FINISHED texture will have: a full chain down to 1x1. Levels past
    /// `src_levels.len()` are box-filtered on the GPU from the level above, exactly as the CPU
    /// transcode does in RGBA8.
    pub levels: u32,
    /// The guest's own levels present in `src`, largest first.
    pub src_levels: Vec<SrcLevel>,
}


/// A guest texture whose "decode" is a PERMUTATION, described so the GPU can do it.
///
/// # Why this exists beside [`GpuTranscode`] rather than inside it
/// That one turns lossy blocks into other lossy blocks, and its whole design question is
/// whether the result matches the CPU closely enough. This is the opposite case: the guest's
/// texel is already four 8-bit channels, so the only work is undoing the Morton interleave that
/// decides WHERE a texel lives and applying the SWIZZLE4 channel order. There is no arithmetic
/// and nothing to lose, so it is not a trade at all - and it is the largest single item on the
/// target device, whose own report reads `texture decode by format: 2988.8 MB total - 0x0c raw
/// 2964.5 MB`.
///
/// What the CPU pays today for one of these is the per-texel un-swizzle AND a `writeTexture` of
/// the expanded RGBA8. What it pays through this is one buffer write of the guest's own bytes.
#[derive(Clone, Debug)]
pub struct GpuRawExpand {
    /// The guest's pixel bytes for face 0. Single-face only, like the transcode: a cube map's
    /// six chains are not established.
    pub src: std::sync::Arc<[u8]>,
    /// Texel dimensions of level 0.
    pub width: u32,
    pub height: u32,
    /// Levels the FINISHED texture will have. Levels past `src_levels.len()` are box-filtered
    /// on the GPU from the level above, by the same `halve` shader the transcode uses.
    pub levels: u32,
    /// The SWIZZLE4 selector - bits 12..14 of the guest's `SceGxmTextureFormat`, naming the
    /// channel order. The shader's arms are `software_rasterizer::swizzle4`'s, one for one.
    pub swizzle: u32,
    /// The guest's own levels present in `src`, largest first. `blocks_x` carries the level's
    /// ROW STRIDE IN TEXELS (the guest stride over four) for a linear level, and is unread for
    /// a swizzled one, which addresses through `padded_x`/`padded_y`.
    pub src_levels: Vec<SrcLevel>,
    /// The BLOCK codec the source levels are in, or `None` for an uncompressed source.
    ///
    /// THIS IS WHAT TAKES A PHONE'S BC DECODE OFF ITS CPU, AND IT COSTS NO QUALITY.
    ///
    /// A GPU with no BC support has to expand every compressed guest texture to RGBA8, and
    /// `transcoded_source` deliberately declines to re-encode one that already fits the budget
    /// - re-encoding to ETC2 is a second LOSSY step and buys only megabytes. So those textures
    /// took the CPU decode: MEASURED on the user's device, one frame's working set is 130 MB
    /// with `0x85 BC -> RGBA8 x136 (98.1 MB)` in it, and the run's slowest frames are half a
    /// second each at ordinary host-call counts.
    ///
    /// That reasoning is sound and its premise was incomplete: the alternative is not only the
    /// lossy re-encode. The `decode_bc` compute pipeline already exists as stage ONE of the
    /// BC->ETC2 transcode, so the blocks can be expanded to RGBA8 on the GPU and STOPPED there
    /// - the same bytes the CPU decode produces, at the RGBA8 memory cost the policy already
    /// accepts. `gpu_bc_expand_matches_the_cpu_decoder` is what says "the same bytes".
    pub codec: Option<SourceCodec>,
}


/// One guest mip level inside [`GpuTranscode::src`].
#[derive(Clone, Copy, Debug)]
pub struct SrcLevel {
    /// Byte offset of this level from the start of `src`.
    pub byte_offset: u32,
    pub width: u32,
    pub height: u32,
    /// Blocks needed to cover the level, in the SOURCE codec's block geometry (4x4 for PVRTC
    /// 4bpp and for BC, 8x4 for PVRTC 2bpp).
    pub blocks_x: u32,
    pub blocks_y: u32,
    /// The power-of-two-padded grid a SWIZZLED level's Morton addressing runs over. Equal to
    /// `blocks_x`/`blocks_y` when the level is stored linearly.
    pub padded_x: u32,
    pub padded_y: u32,
    /// Block rows are Morton-ordered over the padded grid rather than laid out linearly.
    pub swizzled: bool,
}


/// The compressed format the GUEST stored a texture in, as the GPU decoder needs to read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceCodec {
    /// PVRTC1 (`two = false`) or PVRTC2, at 2 or 4 bits per texel.
    Pvrtc { two: bool, four_bpp: bool },
    /// The guest's `UBC1`/`UBC2`/`UBC3` (base formats `0x85`/`0x86`/`0x87`), which ARE BC1/2/3.
    ///
    /// On a desktop these pass through untouched and this never runs. It exists for an adapter
    /// with no BC at all - the target device - where the alternatives are an RGBA8 expansion at
    /// four times the size or a CPU decode plus a CPU re-encode, which is the single most
    /// expensive path in the texture pipeline.
    Bc { base_format: u32 },
}

impl SourceCodec {
    /// Bytes in one SOURCE block. PVRTC is always 8; BC1 is 8 and BC2/BC3 are 16.
    pub fn block_bytes(self) -> u32 {
        match self {
            SourceCodec::Pvrtc { .. } | SourceCodec::Bc { base_format: 0x85 } => 8,
            SourceCodec::Bc { .. } => 16,
        }
    }
}


/// The per-material forward-lighting inputs the GPU `fs_opaque` needs to reproduce the
/// software rasterizer's `shade_lit`: a base-colour `tint`, one directional light
/// (`light_dir` world-space direction-to-light + `light_col`), and a flat `ambient`. The
/// runtime reflects these from the fragment program; neutral values (tint 1, light col 1,
/// modest ambient) make it a pass-through for a 2D/UI draw. Kept engine-neutral here so
/// `vitars-platform` stays free of any runtime dependency.
#[derive(Clone, Copy, Debug)]
pub struct GxmMaterial {
    pub tint: [f32; 3],
    pub light_dir: [f32; 3],
    pub light_col: [f32; 3],
    pub ambient: [f32; 3],
}

impl Default for GxmMaterial {
    fn default() -> Self {
        GxmMaterial {
            tint: [1.0, 1.0, 1.0],
            light_dir: [0.0, 1.0, 0.0],
            light_col: [1.0, 1.0, 1.0],
            ambient: [0.35, 0.35, 0.35],
        }
    }
}


/// One ready-to-draw call, CPU-decoded by the runtime into a canonical vertex
/// layout so the GPU never decodes a GXM attribute format. The vertex layout is
/// fixed: position `float32x3` at offset 0, texcoord `float32x2` at offset 12
/// (already divided by the draw's uv scale), color `unorm8x4` at offset 20, and the
/// world-space normal `float32x3` at offset 24 (baked by the runtime from the object
/// normal and the model-to-world matrix, for the opaque lighting term), stride 36.
/// Indices are always 32-bit. `texture` is `None` for an untextured draw (the renderer
/// binds a 1x1 white texel so one shader path serves both).
#[derive(Clone, Debug)]
pub struct GxmDraw {
    pub space: DrawSpace,
    pub vertices: Vec<u8>,
    pub indices: Vec<u8>,
    pub index_count: u32,
    pub texture: Option<GxmTexture>,
    /// The per-material lighting inputs for the opaque path (ignored when `opaque` is false).
    pub material: GxmMaterial,
    /// True for genuinely opaque 3D geometry: an MVP-space draw that also writes depth
    /// (`front_depth_write != SCE_GXM_DEPTH_WRITE_DISABLED`). Drives BOTH the pipeline
    /// (depth-tested opaque replace) AND the fragment combine (the albedo texel is taken
    /// straight, tone-mapped by `exposure`, alpha forced to 1). This is the software
    /// rasterizer's `depth_test` decision, carried here rather than re-derived from
    /// `space` alone - an MVP draw with depth writes DISABLED is a 2D alpha-blended
    /// overlay, not opaque, so keying opacity off MVP-space would wrongly replace and
    /// tonemap it. False = 2D overlay: `vertex_color * texel` modulate, alpha-blended in
    /// submission order.
    pub opaque: bool,
    /// Scene exposure (linear multiplier from `vsCoarseExposureReg`) applied to opaque
    /// draws before a Reinhard tonemap. 1.0 is a no-op (2D/UI and any shader with no
    /// exposure uniform), so the tonemap is skipped and the color passes through.
    pub exposure: f32,
    /// The guest's real vertex+fragment shaders + their draw inputs, for the GXP->WGSL
    /// recompiler (live guest-shader) path. `Some` only when the runtime captured it
    /// (`VITARS_GXP_LIVE`); the renderer links + caches a pipeline and ALWAYS falls back
    /// to the fixed-function fields above on any link/format error. See [`GxpRecompile`].
    pub gxp: Option<GxpRecompile>,
    /// This draw has NO valid fixed-function representation: its geometry carries neither a
    /// texcoord nor a per-vertex colour, so the fixed-function fields above have no colour
    /// source and would paint opaque white. Its real colour lives in the guest's fragment
    /// shader (typically a uniform), so it can only be drawn through `gxp`.
    ///
    /// The scene builder used to DISCARD such a draw outright, silently. That is what made a
    /// retail title's solid-colour UI fills - a button's interior, a panel backing - simply
    /// absent, indistinguishable from the guest never drawing them, and it survived being
    /// stared at in screenshots. Keeping the draw and marking it lets the recompiler render it
    /// exactly; if no recompiled pipeline is available the renderer skips it and SAYS SO,
    /// rather than either dropping it quietly or painting a white rectangle.
    pub shader_only: bool,
    /// The guest's `sceGxmSetRegionClip` for this draw - GXM's hardware SCISSOR. See
    /// [`RegionClip`].
    pub region_clip: RegionClip,
    /// The guest's `sceGxmSetViewport` for this draw, `[xOffset,xScale,yOffset,yScale,
    /// zOffset,zScale]`, with its `SceGxmViewportMode` - see [`viewport_rect`].
    ///
    /// The fixed-function path used to carry no viewport at all and pass the whole target,
    /// on the reasoning that it "packs its own screen-space geometry". It does not: an `Ndc`
    /// or `Mvp` draw arrives in clip space and is mapped onto the attachment here, so a
    /// guest that asked for half of it got twice the rectangle it wanted. That is the
    /// conformance app's viewport scene, which BOTH backends were failing.
    pub viewport: [f32; 6],
    pub viewport_enable: u32,
    /// The guest's stencil state for this draw, as [`GxpRecompile::stencil`] carries it - here
    /// for the FIXED-FUNCTION path, whose draws have no recompile payload to carry it in.
    pub stencil: [u32; 14],
    /// See [`GxpRecompile::two_sided`].
    pub two_sided: bool,
}


/// GXM's region clip (`sceGxmSetRegionClip`), which is the hardware SCISSOR, captured per
/// draw because it is per-draw state exactly as the viewport is.
///
/// # What the two enabled modes mean, and how that was settled
/// `SceGxmRegionClipMode` has four values in the top two bits: `NONE` (0), `ALL`
/// (`0x40000000`), `OUTSIDE` (`0x80000000`) and `INSIDE` (`0xC0000000`). The vitasdk
/// header's prose is ambiguous about which of the two enabled modes keeps the inside of
/// the rectangle and which keeps the outside, and reading it either way makes one of two
/// retail titles blank its own first scene. The titles settle it between them:
///
/// - A retail racer issues `INSIDE` with `0,0 .. 959,543` as the first call of its first
///   scene (a whole-target default), then a run of arbitrary rectangles - `9,0..959,543`,
///   then `0,0..719,543`, `539`, `404`, `302`, `226`, `169`, `127`, `95`, `71`, `53` -
///   which is a closing WIPE. **None of those is a multiple of 32.**
/// - A retail futuristic racer issues `OUTSIDE` with a whole-target rectangle and with
///   `0,0..127,63`, `0,64..63,95`, `0,96..31,127`, `32,96..63,127`, `64,64..95,95`,
///   `64,96..95,127`, `96,64..127,95`, `96,96..127,127` - a disjoint TILING of one
///   128x128 atlas, which only makes sense if each draw is confined to its rectangle.
///   **Every one of those is a multiple of 32.**
///
/// So BOTH enabled modes keep the INSIDE of the rectangle - an inverse reading of either
/// one blanks that title's whole-target default. That half stands.
///
/// **The GRANULARITY half is REFUTED, and by the check that was written to test it.** The
/// reading used to be that `OUTSIDE` clips whole 32-pixel tiles and `INSIDE` clips exactly,
/// on the evidence that every `OUTSIDE` rectangle those two titles issued was 32-aligned and
/// every `INSIDE` one was not. A third title - a retail sports title - issues **512 distinct
/// `OUTSIDE` rectangles in one round**, nearly all unaligned, and they are centred bands
/// moving ONE pixel a frame across a mip chain (`0,33..191,157`, `0,31..191,159`,
/// `0,38..191,152`, ... on 192/160/128/96/64-pixel targets). A scissor that quantised to 32
/// pixels could not animate that at all. Both enabled modes are pixel-exact, which is what
/// [`RegionClip::rect_in`] has always done, so no pixel changes - what changes is that the
/// alignment note is no longer a suspicion. See [`report_region_clip_not_tile_aligned`].
///
/// `ALL` is "clip everything" and is reported rather than guessed at: it has never been
/// observed, and a mode that draws nothing is not something to infer from silence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegionClip {
    /// The raw `SceGxmRegionClipMode` word (the enum lives in the top two bits).
    pub mode: u32,
    /// `[xMin, yMin, xMax, yMax]`, INCLUSIVE, in target pixels - GXM's own convention.
    pub rect: [u32; 4],
}


/// The widest and tallest render target GXM can address. A region-clip bound at or above it
/// cannot be describing any target, so it is a wrapped coordinate rather than a rectangle
/// written for a different surface - see [`RegionClip::rect_in`] for why the two must be told
/// apart and what it cost when they were not.
pub const MAX_SURFACE_EXTENT: u32 = 4096;

impl RegionClip {
    pub const NONE: u32 = 0x0000_0000;
    pub const ALL: u32 = 0x4000_0000;
    pub const OUTSIDE: u32 = 0x8000_0000;
    pub const INSIDE: u32 = 0xC000_0000;
    /// Tile side in pixels, for the alignment CHECK only. Nothing rounds by it: the check
    /// exists so that the one case where tile-granularity and pixel-granularity differ
    /// cannot pass silently.
    pub const TILE: u32 = 32;

    /// This draw's scissor rectangle in pixels of a `w` x `h` attachment, as
    /// `(x, y, width, height)`, or `None` for "the whole attachment".
    ///
    /// The GXM rectangle is INCLUSIVE at both ends, so the width is `xMax - xMin + 1`.
    /// Clamped into the attachment: Vulkan rejects a scissor that leaves it, and a rejected
    /// pass loses every draw in it, which is a far worse failure than a clamped rectangle.
    pub fn rect_in(&self, w: u32, h: u32) -> Option<(u32, u32, u32, u32)> {
        match self.mode & 0xC000_0000 {
            Self::NONE => None,
            Self::ALL => Some((0, 0, 0, 0)),
            // A RECTANGLE THAT DOES NOT FIT THIS TARGET WAS NOT WRITTEN FOR IT.
            //
            // The guest's region clip is CONTEXT state, not scene state, so a rectangle set for
            // one render target is still in the context when the next scene begins. One retail
            // title paginates a 1024x512 atlas through region clips and then draws its whole
            // FIGHT into a 640x368 display surface, and on some runs the atlas's last rectangle
            // - `0,0 .. 1023,127` - is what the display pass inherits. Applied, it scissors the
            // frame to its top 128 rows: the world, the HUD and the composite all stop at a
            // hard horizontal line two thirds up, which is exactly the picture that arrives.
            //
            // A rectangle whose far edge is outside the target cannot be a statement about the
            // target, so it is not honoured. Clamping instead keeps the narrowing axis and the
            // broken frame with it; ignoring costs nothing where the clip was meant to cover
            // everything anyway, which is the only other way a rectangle overflows.
            // BUT A COORDINATE THAT NAMES NO SURFACE AT ALL IS NOT A FOREIGN RECTANGLE.
            //
            // `sceGxmSetRegionClip` takes its four bounds as `unsigned int` and this engine
            // stores them as the guest passed them. A title that computes `xMax` from a
            // subtraction that goes negative therefore hands over a WRAPPED value, and one
            // does: MEASURED on a retail golf title, 698 clips of the shape
            // `0,139 .. 4294966581,304` - `xMax` is -715. That is not a rectangle written for
            // some other render target, it is the guest's own arithmetic underflowing, and the
            // hardware truncates it to its control word's field width and clips to the surface.
            // Refusing it as foreign un-scissored a horizontal band the title's menu draws
            // across the full width, and changed the picture ([[vitars-a-region-clip-outlives-
            // its-scene]] is about the OTHER case and stays).
            //
            // The two are separable without a guess: no GXM render target exceeds
            // [`MAX_SURFACE_EXTENT`], so a bound at or above it cannot be describing a target,
            // while `1023` on a 640-wide one plainly can. Below the cap and outside the target,
            // the rectangle belongs to a different scene and is refused; at or above it, the
            // coordinate is garbage and is CLAMPED, which is what the hardware does with it.
            _ if (self.rect[2] >= w || self.rect[3] >= h)
                && self.rect[2] < MAX_SURFACE_EXTENT
                && self.rect[3] < MAX_SURFACE_EXTENT =>
            {
                report_region_clip_foreign(*self, w, h);
                None
            }
            _ => {
                let [x0, y0, x1, y1] = self.rect;
                let x = x0.min(w);
                let y = y0.min(h);
                // `x1`/`y1` are inclusive; `+1` cannot overflow a sane rectangle, and a
                // saturating add keeps a garbage one from wrapping to an empty scissor.
                let right = x1.saturating_add(1).min(w);
                let bottom = y1.saturating_add(1).min(h);
                Some((x, y, right.saturating_sub(x), bottom.saturating_sub(y)))
            }
        }
    }
}


/// `SCE_GXM_VIEWPORT_DISABLED` - the guest asked for NO viewport transform, and the draw
/// covers the whole render target whatever the viewport registers still hold.
///
/// `SCE_GXM_VIEWPORT_ENABLED` is **0**, which is also the context default, so a title that
/// never calls `sceGxmSetViewportEnable` is enabled throughout - the same shape as
/// `SCE_GXM_FRAGMENT_PROGRAM_ENABLED`.
pub const SCE_GXM_VIEWPORT_DISABLED: u32 = 0x0001_0000;


/// The guest's `sceGxmSetViewport` as a RECTANGLE of a `w` x `h` render target -
/// `(x, y, width, height)` in pixels, or `None` for "the whole target".
///
/// # Why this is one function and not one per backend
/// GXM states a viewport as an OFFSET and a SCALE per axis, in pixels, where the scale is a
/// HALF-extent: `screen = offset + scale * ndc`. Read the other way round - scale as a full
/// extent - a draw covers twice its rectangle, which on a half-width viewport is the whole
/// target and looks like a viewport that was never applied at all. That is exactly what the
/// conformance app's viewport scene was built to catch, and BOTH backends were failing it: the
/// software rasteriser mapped an `Ndc` vertex straight onto the full target, and the GPU
/// fixed-function arm passed `full` because "the fixed-function path has never carried a
/// viewport". A second transcription of the convention is how the two would drift again, so the
/// software rasteriser, the GPU recompiled arm and the GPU fixed-function arm all read the
/// rectangle from HERE.
///
/// `enable` is the raw `SceGxmViewportMode` word: [`SCE_GXM_VIEWPORT_DISABLED`] means the guest
/// turned the transform off and the registers are stale state, not a request.
///
/// The Y flip is NOT in the rectangle: GXM's `yScale` is normally NEGATIVE (ndc +1 is the TOP
/// of the screen) and a Vulkan viewport cannot express a vertical flip, so the rectangle carries
/// `|yScale|` and each backend applies the sense itself - the recompiled arm through
/// `inject_clip_fixup`, the software rasteriser directly in its own projection, which is why
/// only the software path is exact for a POSITIVE `yScale`.
pub fn viewport_rect(
    enable: u32,
    vp: &[f32; 6],
    w: u32,
    h: u32,
) -> Option<(f32, f32, f32, f32)> {
    let [xo, xs, yo, ys, _, _] = *vp;
    if enable == SCE_GXM_VIEWPORT_DISABLED {
        return None;
    }
    // All-zero is the sentinel for "the guest never called sceGxmSetViewport", not a
    // request for a zero-area viewport. A zero SCALE with a nonzero offset would be a
    // degenerate viewport and is reported below rather than silently ignored.
    if vp.iter().all(|v| *v == 0.0) {
        return None;
    }
    if !vp.iter().all(|v| v.is_finite()) {
        report_viewport_problem(vp, "it contains a non-finite component");
        return None;
    }
    if ys > 0.0 {
        // ndc +1 lands at the BOTTOM of the rect. Vulkan's viewport cannot express a vertical
        // flip (it requires a positive height), so on the recompiled arm the CLIP FIXUP does
        // it instead - see `inject_clip_fixup`, which negates clip y for exactly these draws.
        // The rect below takes `|yScale|`, which is then the right extent.
        //
        // Still reported, because "this pass is mirrored relative to a Vulkan viewport" is a
        // fact about the guest worth seeing once, and because if the correction is ever
        // disabled this line is the only thing that names the passes it was carrying.
        report_viewport_problem(vp, "yScale is POSITIVE - ndc +1 is the BOTTOM of this rect, which a Vulkan viewport cannot express; the clip fixup negates y for these draws instead");
    }
    let (x, y) = (xo - xs.abs(), yo - ys.abs());
    let (vw, vh) = (2.0 * xs.abs(), 2.0 * ys.abs());
    if vw <= 0.0 || vh <= 0.0 {
        report_viewport_problem(vp, "it has a zero-area rectangle");
        return None;
    }
    // Already the whole target: setting it is a no-op and skipping it keeps the common
    // fullscreen case free of state changes.
    if x == 0.0 && y == 0.0 && vw == w as f32 && vh == h as f32 {
        return None;
    }
    // Vulkan rejects a viewport that leaves the attachment. Clamp INTO the target and say
    // so: rendering the pass at the wrong rect is wrong, but dropping the viewport
    // entirely is wrong in a way that looks like nothing happened.
    let (cx, cy) = (x.max(0.0), y.max(0.0));
    let (cw, ch) = ((vw + x.min(0.0)).min(w as f32 - cx), (vh + y.min(0.0)).min(h as f32 - cy));
    if (cx, cy, cw, ch) != (x, y, vw, vh) {
        report_viewport_problem(
            vp,
            &format!(
                "it asks for ({x}, {y}, {vw}, {vh}) which leaves a {w}x{h} target - \
                 CLAMPED to ({cx}, {cy}, {cw}, {ch})"
            ),
        );
    }
    if cw <= 0.0 || ch <= 0.0 {
        return None;
    }
    Some((cx, cy, cw, ch))
}


/// `VITARS_GXM_VIEWPORT=0` - the NEGATIVE CONTROL for the guest viewport reaching the
/// FIXED-FUNCTION GPU arm and the SOFTWARE rasteriser, which is exactly what this project
/// changed when the GXM pipeline-conformance app's viewport scene failed on both.
///
/// It is scoped to those two paths on purpose, and that scoping is the whole point: the
/// RECOMPILED arm has always applied the viewport, so a flag that also switched that off would
/// not be a control for the change - it would be a third behaviour nothing ever shipped, and a
/// picture A/B against it could not attribute a single pixel.
///
/// A rendering change that cannot be turned off cannot be measured, and this one moves where
/// every clip-space draw of every title lands. Not a quality setting: the guest's viewport is
/// the guest's, and the DEFAULT is to honour it everywhere.
pub fn viewport_reaches_fixed_function() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::knobs::var("VITARS_GXM_VIEWPORT").ok().as_deref() != Some("0"))
}


/// Say so, once per distinct (viewport, complaint), that a guest viewport could not be applied
/// as written. See [`viewport_rect`].
fn report_viewport_problem(vp: &[f32; 6], what: &str) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<HashSet<(String, String)>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
    let vps = format!("{vp:?}");
    if seen.insert((vps.clone(), what.to_string())) {
        report!("gxm viewport {vps}: {what}");
    }
}


/// Report - once per distinct rectangle and target - that a region clip was NOT honoured because
/// its rectangle lies outside the render target it reached. See [`RegionClip::rect_in`].
///
/// This is a finding, not a heartbeat: it means the guest's context still holds a rectangle from
/// an earlier scene, and every draw of this pass would have been scissored by a rectangle
/// written for a differently-sized target.
fn report_region_clip_foreign(clip: RegionClip, w: u32, h: u32) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<(u32, [u32; 4], u32, u32)>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert((clip.mode, clip.rect, w, h)) {
        return;
    }
    report_warn!(
        "gxm region clip: mode {:#x} over {},{} .. {},{} reached a {w}x{h} target - its far edge is OUTSIDE that target, so the rectangle was written for a different one and is NOT honoured. The guest's region clip is context state and survives a scene change; applying this one scissors the whole pass to a rectangle it never meant.",
        clip.mode, clip.rect[0], clip.rect[1], clip.rect[2], clip.rect[3]
    );
}


/// Everything the GXP->WGSL recompiler needs to draw one call with the guest's real
/// vertex+fragment shaders, snapshotted by the runtime and carried as plain data (no GPU or
/// runtime dependency). The renderer links the pair on first sight, caches the pipeline by
/// shader identity, and ALWAYS falls back to the fixed-function path on any link/format
/// error - a wrong translation never paints a pixel.
#[derive(Clone, Debug)]
pub struct GxpRecompile {
    /// The vertex `SceGxmProgram` container bytes. Shared, not owned: the capture reads each
    /// container out of guest memory once and every draw bound to it carries the same `Arc`,
    /// so building a frame's draw list does not copy a few kilobytes per draw.
    pub vprog: std::sync::Arc<[u8]>,
    /// The fragment `SceGxmProgram` container bytes. Shared for the same reason as `vprog`.
    pub fprog: std::sync::Arc<[u8]>,
    /// The vertex program the fragment was PATCHED against, when it is not `vprog`; empty
    /// otherwise. See `capture::Draw::fprog_patched_vprog` and `LinkOptions::patched_against`.
    pub fprog_patched_vprog: std::sync::Arc<[u8]>,
    /// Raw vertex default-uniform-buffer (SA bank) bytes, as the guest wrote them.
    /// Shared, not owned - see `capture::Draw::vert_sa` for the measurement behind that.
    pub vert_sa: std::sync::Arc<[u8]>,
    /// Raw fragment default-uniform-buffer (SA bank) bytes, as the guest wrote them. Shared.
    pub frag_sa: std::sync::Arc<[u8]>,
    /// Guest address `frag_sa` was read from (0 = none). See `capture::Draw::frag_sa_addr`:
    /// the bytes say what the draw got, the address is what a store watch can be pointed at.
    pub frag_sa_addr: u32,
    /// The guest-memory WINDOWS the recompiled vertex shader's 0xE8 memory loads read
    /// through, in the order the shader's `gxp_mem` binding lays them out:
    /// `(window guest base address, the window's bytes at draw time)` each. EMPTY for a
    /// program that loads no memory; a draw whose PIPELINE declares windows but carries none
    /// here is DROPPED with a report rather than fed fabricated bytes.
    pub mem_windows: Vec<(u32, std::sync::Arc<[u8]>)>,
    /// The same, for the FRAGMENT stage's own `gxp_fmem` binding, snapshotted from the
    /// FRAGMENT uniform-buffer table. Empty for the overwhelming majority of programs.
    pub frag_mem_windows: Vec<(u32, std::sync::Arc<[u8]>)>,
    /// The buffers the FRAGMENT program's guest-memory STORES write through, in the order its
    /// store binding lays them out (`vitars_shader::module::resolve_store_windows`):
    /// `(guest base address, the guest bytes there at draw time)` each - the bytes SEED the
    /// renderer's writable mirror of that memory (see `the Vulkan renderer` `store_mirrors`). Empty for
    /// every program that does not store.
    pub frag_store_windows: Vec<(u32, std::sync::Arc<[u8]>)>,
    /// Raw guest vertex stream bytes (stream 0) exactly as bound.
    ///
    /// Shared with the capture that snapshotted it rather than copied: this is the whole
    /// mesh of one draw, and copying it per draw per frame measured 2.4-3.2 MB of
    /// allocate-and-free every frame on a 500-700 draw scene. Sharing also gives the
    /// buffer an identity anything derived from it can be cached against.
    pub vertices: std::sync::Arc<[u8]>,
    /// Byte stride of one guest vertex within `vertices`.
    pub vertex_stride: u32,
    /// Guest vertex attributes: stream byte offset + raw GXM format + component count, keyed
    /// to the recompiler's vertex-input `@location` by `reg_index` (the attribute base lane).
    /// SHARED, not owned - and the sharing is with the vertex PROGRAM. The list is a pure
    /// function of the guest's declared attributes, which are fixed when the vertex program is
    /// created, so building a fresh `Vec` per draw allocated and copied a CONSTANT hundreds of
    /// times a frame. See `RenderSceneBuilder::gxp_attributes`.
    pub attributes: std::sync::Arc<[GxpAttr]>,
    /// The draw's index buffer, already expanded to a flat winding-normalized triangle-LIST
    /// of `u32`s. Shared, and CACHED by the builder against the guest index buffer it was
    /// expanded from: the guest's own index bytes do not change from frame to frame for
    /// static geometry, so expanding them again every frame is pure repetition.
    pub indices: std::sync::Arc<[u8]>,
    /// Number of indices.
    pub index_count: u32,
    /// True = 32-bit indices, false = 16-bit (GXM index format 0).
    pub index_u32: bool,
    /// GXM primitive type word (drives the pipeline topology).
    pub primitive: u32,
    /// Decoded textures bound per fragment sampler unit.
    /// SHARED, not owned, for the same reason [`crate::gpu::GxmDraw`]'s capture-side list is
    /// (`capture::Draw::textures`): for a fixed set of bindings every draw of a scene produces
    /// a bitwise identical list, and the capture already hands those draws ONE `Arc`. Deriving
    /// a fresh `Vec` from it per draw threw that away - **3,782 decode-cache lookups and 672
    /// allocations a frame** on a retail sports title, to rebuild a list the previous draw had.
    /// See `RenderSceneBuilder::gxp_textures`.
    pub textures: std::sync::Arc<[GxpTex]>,
    /// Decoded textures bound per VERTEX sampler unit. Separate list, because the two stages
    /// number their units independently - and a vertex program that samples is building its
    /// geometry from what it reads, so binding the fragment's texture here draws a wrong mesh
    /// rather than shading a surface wrongly.
    /// Shared for the same reason [`Self::textures`] is, and out of the same per-set cache.
    pub vertex_textures: std::sync::Arc<[GxpTex]>,
    /// Depth write enabled for this draw (GXM `front_depth_write != DISABLED`).
    pub depth_write: bool,
    /// GXM depth-compare function word (`SceGxmDepthFunc`).
    pub depth_func: u32,
    /// GXM `sceGxmSetFrontDepthBias(factor, units)`: the polygon offset for this draw.
    /// `(0, 0)` - the default - is no bias, which is what most draws carry.
    pub depth_bias: (i32, i32),
    /// GXM cull-mode word (`SceGxmCullMode`).
    pub cull_mode: u32,
    /// Whether the guest left the FRAGMENT PROGRAM enabled for this draw
    /// (`sceGxmSetFrontFragmentProgramEnable`). `false` is a legal and common GXM state: the
    /// draw rasterises and updates DEPTH and STENCIL and writes no colour at all. It is how a
    /// title writes a depth prepass, and how one title clears its depth buffer mid-scene -
    /// a fullscreen triangle with `DEPTH_FUNC_ALWAYS`, depth write on and the fragment program
    /// off. Ignoring it painted that clear's shader output (opaque black) over the finished
    /// world every frame.
    pub fragment_program_enabled: bool,
    /// The bound fragment program's `SceGxmProgram*`. Diagnostic only - it names which
    /// `SceGxmFragmentProgram` a draw used, which the shader bytes cannot: a title can register
    /// one fragment shader twice with different blend equations (one title's 2D primitive-render
    /// program is registered both with a NULL `blendInfo` and with straight-alpha src-over), and
    /// the two render completely differently from identical bytes.
    pub fprog_header: u32,
    /// Whether this draw is alpha-blended (a 2D/overlay draw, not opaque geometry).
    ///
    /// A HEURISTIC read off the geometry, kept only for the fixed-function path. The
    /// recompiler path uses `blend_state`, which is the guest's own answer.
    pub blend: bool,
    /// The blend equation the guest baked into this draw's fragment program, as raw GXM enum
    /// values: `[color_mask, color_func, alpha_func, color_src, color_dst, alpha_src,
    /// alpha_dst]`.
    ///
    /// Carried as a plain array rather than the capture type so this crate stays independent
    /// of the capture crate, exactly as `depth_func` and `cull_mode` are carried.
    pub blend_state: [u8; 7],
    /// GXM viewport `[xOffset,xScale,yOffset,yScale,zOffset,zScale]` mapping the guest clip
    /// output to the framebuffer. All-zero means the guest left the default (fullscreen).
    pub viewport: [f32; 6],
    /// The guest's `SceGxmViewportMode` - see [`SCE_GXM_VIEWPORT_DISABLED`]. Carried beside
    /// `viewport` because the two are only meaningful together: the registers keep their last
    /// values after `sceGxmSetViewportEnable(DISABLED)`, so a rectangle applied without
    /// consulting this is a transform the guest switched off.
    pub viewport_enable: u32,
    /// The draw's STENCIL state, straight from the guest's `sceGxmSet{Front,Back}StencilFunc`
    /// and `...StencilRef`: `[func, fail_op, depth_fail_op, depth_pass_op, compare_mask,
    /// write_mask, ref]` for the FRONT face, then the same seven for the BACK face. Raw GXM
    /// enums; see [`gxm_stencil_state`].
    pub stencil: [u32; 14],
    /// `SCE_GXM_TWO_SIDED_ENABLED`: with it off the hardware applies the FRONT stencil state
    /// to both faces, and the back words above are recorded but not consulted.
    pub two_sided: bool,
}


/// One guest vertex attribute for the recompiler path: where it sits in the stream and its
/// raw GXM format, so the pipeline builds a matching `Vulkan` vertex layout.
#[derive(Clone, Copy, Debug)]
pub struct GxpAttr {
    /// The vertex program's attribute resource index = the recompiler's `@location` base lane.
    pub reg_index: u16,
    /// Byte offset of this attribute within a vertex.
    pub offset: u16,
    /// Raw `SceGxmAttributeFormat` value.
    pub gxm_format: u8,
    /// Component count (1..4).
    pub components: u8,
}


/// A decoded texture bound to a specific fragment sampler unit for the recompiler path.
#[derive(Clone, Debug)]
pub struct GxpTex {
    /// The sampler unit the fragment program samples this from (`t{unit}`/`s{unit}`).
    pub unit: u8,
    /// The decoded, GPU-ready texture.
    pub tex: GxmTexture,
    /// The texture's own LOD bias, in mip levels, which every implicit-LOD fragment sample of
    /// this unit adds (the shader reads it from the per-draw `@group(3)` block). Per BINDING, not
    /// on [`GxmTexture`]: one decoded image is bound at many biases, and the decode cache shares it.
    pub lod_bias: f32,
}


/// Stride of the canonical [`GxmDraw`] vertex: pos(12) + uv(8) + color(4) + world-normal(12).
pub const GXM_VERTEX_STRIDE: u64 = 36;


/// Where a scene's pixels land: the guest address of its colour surface and that
/// surface's size. A frame is usually several scenes - offscreen passes that render
/// shadow maps, reflections, the 3D world - followed by one that composites them onto
/// the display buffer, and the composite samples the earlier ones as TEXTURES. Matching
/// a sampled texture's data pointer against these is what lets the renderer bind what it
/// actually drew instead of the guest bytes, which the GPU never wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RttTarget {
    pub data_addr: u32,
    pub width: u32,
    pub height: u32,
    /// The guest's `SceGxmColorFormat` of the surface, verbatim. Decides whether the pass is
    /// rendered through the ordinary 8-bit UNORM attachment or, for a 64-bit format, as RAW
    /// words into an `Rg32Uint` one - see [`raw64_color_format`].
    pub format: u32,
    /// The guest asked for GAMMA-CORRECT writes on this surface
    /// (`sceGxmColorSurfaceSetGammaMode`), so the hardware sRGB-encodes every value the ROP
    /// stores. Rendering through an sRGB view of the same texture reproduces that exactly -
    /// including doing it AFTER blending, which is where the hardware does it too.
    pub gamma: bool,
    /// The guest asked for `SCE_GXM_COLOR_SURFACE_SCALE_MSAA_DOWNSCALE` on this surface, which
    /// means the surface STORES the resolved image: its stored size is the sampled size, and
    /// the pass behind it was rasterised with more samples than that per pixel. How many is
    /// [`Self::multisample`] - the two are halves of one setting and neither is readable alone.
    pub msaa_downscale: bool,
    /// The `SceGxmMultisampleMode` of the render target this pass rasterises through:
    /// 0 = NONE, 1 = 2X, 2 = 4X. See [`gxm_sample_count`] for the mapping to a GPU sample
    /// count and for why 2X cannot be reproduced exactly.
    pub multisample: u32,
    /// The colour surface's row pitch in PIXELS (`strideInPixels`), 0 when unknown.
    pub stride_px: u32,
}


/// The GPU sample count that reproduces a `SceGxmMultisampleMode`.
///
/// # This is MSAA, and the difference from supersampling is the whole point
/// Multisampling rasterises COVERAGE and DEPTH at N samples per pixel but invokes the
/// fragment shader ONCE per pixel, at the pixel centre, and gives every covered sample that
/// one result. Supersampling invokes it once per SAMPLE. On an ordinary colour image the two
/// look nearly identical, which is why rendering a 2x2 image and box-averaging it passed for
/// MSAA here for a while. They are not the same program:
///
/// - Inside a triangle, MSAA's N samples are N copies of one value, so the resolve returns it
///   EXACTLY. Supersampling's N samples are the shader evaluated at N different positions, so
///   the resolve returns their mean - which equals the centre value only when the shader is
///   linear in position.
/// - MEASURED, and it is why the 2x2 raster had to be left off: this title's 1024x1024 shadow
///   map is a fragment program writing a DEPTH into a colour surface. Averaging four depths
///   sampled at four positions gives a depth belonging to none of them, so the shadow
///   comparison biased towards occluded and the track's dappled sunlight flattened into
///   uniform shade over 17.6% of the frame. Under MSAA that surface's interior is bit-exact,
///   because there is one shaded value per pixel to begin with.
///
/// So the guest's request is reproduced by a real multisampled attachment, not by a finer
/// raster. That also makes it CHEAPER than the 2x2 path it replaces: one shader invocation
/// per pixel instead of four.
///
/// # 2X is an approximation and says so at the call site
/// Vulkan guarantees sample counts 1 and 4 only, so `SCE_GXM_MULTISAMPLE_2X` is served with 4
/// samples: more antialiasing than the title asked for rather than less, and never a
/// different image where the shader is what MSAA promises it is (one invocation per pixel).
/// Whether a guest `SceGxmColorFormat` is a 64-bit surface, which this renderer stores as the
/// fragment's RAW register pair in an `Rg32Uint` attachment rather than as a converted colour.
///
/// The hardware stores a fragment's first two output registers into such a surface as they
/// are - a program writing packed halves gets an F16F16F16F16 image, one writing packed bytes
/// gets those bytes - and a sampler declared over the same memory reads whatever bits are
/// there. MEASURED on a baseball title: its crowd impostor atlas is rendered into an
/// F16F16F16F16 surface by a program that packs RGBA8 pairs into its colour registers, and the
/// crowd reads it back as a U32U32 texture. Through an 8-bit UNORM attachment those bits
/// were float-converted and clamped, the atlas held nothing usable, and the stands were empty.
/// The 32-bit floating formats (F16F16, F32, F11F11F10, U2F10F10F10...) are NOT this: they
/// are converted colours on an `Rgba16Float` attachment - see [`float_color_format`].
pub fn raw64_color_format(format: u32) -> bool {
    // F16F16F16F16 and F32F32 - the two 64-bit members of the colour-format enum.
    matches!(format & 0xff80_0000, 0x0100_0000 | 0x1100_0000)
}


/// Whether a guest `SceGxmColorFormat` is F11F11F10, the packed FLOATING-POINT format a title
/// renders HDR light and exposure into. It is rendered into an `Rgba16Float` attachment
/// ([`FLOAT_TARGET_FORMAT`]) so values above 1.0 survive; `VITARS_GXM_FLOAT_TARGETS=0` is the
/// arm back to the 8-bit UNORM attachment every other 32-bit format uses.
///
/// MEASURED on a fighting title: its exposure chain renders a luminance reduction through
/// 16x96 and 32x192 F11F11F10 targets. Clamped to 8 bits there, the average it measured was
/// wrong by whatever lay above 1.0 and the tone-map it drove blew the stage out to flat cyan.
///
/// One difference remains, named: the format has no alpha channel, so on the console a sample
/// of it reads alpha 1.0, while this attachment keeps whatever alpha the fragment wrote.
///
/// # The other 32-bit float formats take the same attachment
/// `U2F10F10F10`, `F16`, `F16F16` and `F32` are HDR surfaces too, and on the UNORM attachment
/// they clamped exactly as F11F11F10 did. MEASURED on an action title: it renders
/// its whole world into a 720x408 `U2F10F10F10` target and its exposure through 32x32 `F32`
/// ones; clamped, the tone-map read a world capped at 1.0 against a clamped average and the
/// night prologue came out near-black. The 10-bit unsigned floats and F16 are EXACT in f16 (5
/// exponent bits, fewer mantissa bits); F32 keeps its range but rounds to f16's 11-bit
/// significand - a named difference from the console, far smaller than a clamp at 1.0. As
/// with F11F11F10, `U2F10F10F10`'s 2-bit alpha is kept at the fragment's full precision.
/// `VITARS_GXM_FLOAT_TARGETS_WIDE=0` is the arm back to F11F11F10 alone.
pub fn float_color_format(format: u32) -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    static WIDE: OnceLock<bool> = OnceLock::new();
    let member = match format & 0xff80_0000 {
        0x2100_0000 => true,
        // SE5M9M9M9 with the packed floats: a byte
        // attachment clamps its HDR lanes to black.
        0x3100_0000 | 0x4100_0000 | 0xF000_0000 | 0x0080_0000 | 0x1080_0000 => *WIDE.get_or_init(|| {
            crate::knobs::var("VITARS_GXM_FLOAT_TARGETS_WIDE").map(|v| v.trim() != "0").unwrap_or(true)
        }),
        _ => false,
    };
    member && *ON.get_or_init(|| crate::knobs::var("VITARS_GXM_FLOAT_TARGETS").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Map a `SceGxmColorFormat` to the `SceGxmTextureFormat`
/// naming the same pixels, with whether the mapping is
/// exact. The two enums are separate numberings of the
/// same set: a colour format's base occupies bits 31:28
/// plus bits 24 and 23 (mask `0xF1800000`) and its swizzle
/// bits 21:20, while a texture format's base is bits
/// 31:24 and its swizzle bits 14:12. Within the four- and
/// three-component families the swizzle enumerations agree
/// name for name, so those shift straight across; the one-
/// and two-component families do not, and a nonzero
/// swizzle there has no established equivalent. Both
/// tables are from the SDK's `gxm.h`.
///
/// An inexact spelling still returns the texture format a
/// surface's background texture has always carried - the
/// right geometry, possibly the wrong channel order - so
/// a caller sizing a target from it keeps that geometry.
/// A caller that would read pixels through the mapping
/// must refuse where the exact flag is false instead.
pub fn color_format_to_texture_format(color_format: u32) -> (u32, bool) {
    let base = color_format & 0xF180_0000;
    let swizzle = color_format & 0x0030_0000;
    // (colour base, texture base, does the swizzle enumeration carry across?)
    const TABLE: [(u32, u32, bool); 25] = [
        (0x0000_0000, 0x0C00_0000, true),  // U8U8U8U8
        (0x1000_0000, 0x9800_0000, true),  // U8U8U8
        (0x3000_0000, 0x0500_0000, true),  // U5U6U5
        (0x4000_0000, 0x0400_0000, true),  // U1U5U5U5
        (0x5000_0000, 0x0200_0000, true),  // U4U4U4U4
        (0x6000_0000, 0x0300_0000, true),  // U8U3U3U2
        (0xF000_0000, 0x0B00_0000, false), // F16
        (0x0080_0000, 0x1100_0000, false), // F16F16
        (0x1080_0000, 0x1200_0000, false), // F32
        (0x2080_0000, 0x0A00_0000, false), // S16
        (0x3080_0000, 0x1000_0000, false), // S16S16
        (0x4080_0000, 0x0900_0000, false), // U16
        (0x5080_0000, 0x0F00_0000, false), // U16U16
        (0x6080_0000, 0x0E00_0000, true),  // U2U10U10U10
        (0x8080_0000, 0x0000_0000, false), // U8
        (0x9080_0000, 0x0100_0000, false), // S8
        (0xA080_0000, 0x0600_0000, true),  // S5S5U6
        (0xB080_0000, 0x0700_0000, false), // U8U8
        (0xC080_0000, 0x0800_0000, false), // S8S8
        (0xD080_0000, 0x1400_0000, true),  // U8S8S8U8 -> X8S8S8U8
        (0xE080_0000, 0x0D00_0000, true),  // S8S8S8S8
        (0x0100_0000, 0x1B00_0000, true),  // F16F16F16F16
        (0x1100_0000, 0x1E00_0000, false), // F32F32
        (0x2100_0000, 0x1A00_0000, true),  // F11F11F10
        (0x3100_0000, 0x1900_0000, true),  // SE5M9M9M9
    ];
    // U2F10F10F10 is last so the table above stays one
    // screen; kept separate only to keep the array length
    // honest with its declared size.
    if base == 0x4100_0000 {
        return (0x9A00_0000 | (swizzle >> 8), true);
    }
    let Some(&(_, tex_base, swizzle_carries)) = TABLE.iter().find(|(c, _, _)| *c == base) else {
        // The geometry still has to be right: a title sizes
        // its render targets from this texture's width and
        // height, and getting those wrong is a far larger
        // error than a wrong channel order. U8U8U8U8 is the
        // only format every consumer here can size.
        return (0x0C00_0000, false);
    };
    if !swizzle_carries && swizzle != 0 {
        return (tex_base, false);
    }
    (tex_base | (swizzle >> 8), true)
}


/// `VITARS_MEM_WINDOW_FROM_TARGET=0`: the arm back to a shader memory window that reads the
/// guest's bytes even where this frame rendered a 64-bit target - see
/// `the Vulkan renderer::fill_windows_from_raw_targets`. Read by the capture too, which skips reading
/// the bytes that fill overwrites (see [`raw_window_fill_cover`]).
pub fn mem_window_from_target() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::knobs::var("VITARS_MEM_WINDOW_FROM_TARGET").map(|v| v.trim() != "0").unwrap_or(true))
}


/// `VITARS_MEM_WINDOW_SKIP_COVERED=0`: the arm back to reading, copying and uploading every
/// byte of a memory window the GPU then fills from a raw target (see
/// [`raw_window_fill_cover`]). On by default: those bytes are overwritten before any shader
/// reads them, so skipping them changes no byte the shader sees.
pub fn mem_window_skip_covered() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        mem_window_from_target()
            && crate::knobs::var("VITARS_MEM_WINDOW_SKIP_COVERED").map(|v| v.trim() != "0").unwrap_or(true)
    })
}


/// The row-pitch alignment a multi-row texture-to-buffer copy needs -
/// `Vulkan::COPY_BYTES_PER_ROW_ALIGNMENT`, spelled out so [`raw_window_fill_plan`] builds without
/// the `gpu` feature: the capture asks it too.
pub const WINDOW_COPY_ROW_ALIGN: u64 = 256;


/// One texture-to-buffer copy of [`raw_window_fill_plan`]: `width x rows` texels of a raw 64-bit
/// target from `(x, y)`, landing `window_offset` bytes into the window. `bytes_per_row` is set
/// only for a multi-row copy, whose rows are the surface's own pitch apart in the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowCopy {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub rows: u32,
    pub window_offset: u64,
    pub bytes_per_row: Option<u32>,
}


/// The copies that put a raw 64-bit surface's texels into a memory window over the same guest
/// bytes - see `the Vulkan renderer::fill_windows_from_raw_targets`. `None` when the window
/// `[addr, addr + len)` does not touch the surface (`width x height` texels from `base`, `pitch`
/// texels of eight bytes a row); `Err` names why one that does cannot be filled.
///
/// The overlap is walked in MEMORY order, so a row's pitch padding and the bytes past the
/// surface's last row are skipped rather than written: those keep the guest's bytes, which is
/// what memory holds there. Whole rows go as one copy when the pitch is a legal
/// `bytes_per_row`; otherwise, and for a row the window holds only part of, one row per copy.
pub fn raw_window_fill_plan(
    addr: u32,
    len: u32,
    base: u32,
    width: u32,
    height: u32,
    pitch: u32,
) -> Option<Result<Vec<WindowCopy>, &'static str>> {
    let row = u64::from(pitch.max(width)) * 8;
    let (lo, hi) = (u64::from(addr), u64::from(addr) + u64::from(len));
    let (sb, se) = (u64::from(base), u64::from(base) + row * u64::from(height));
    if hi <= sb || lo >= se || row == 0 {
        return None;
    }
    let start = lo.max(sb);
    // A copy into a buffer lands on a multiple of the texel size, and a window that splits a
    // texel holds half of one: neither can be expressed as a texel copy.
    if (start - sb) % 8 != 0 || (start - lo) % 8 != 0 {
        return Some(Err("the window does not start on a texel boundary of the surface"));
    }
    let bulk = row % WINDOW_COPY_ROW_ALIGN == 0;
    let mut out = Vec::new();
    // `at` is the window byte being filled, `(x, y)` the texel memory holds there.
    let mut at = start - lo;
    let mut y = ((start - sb) / row) as u32;
    let mut x = (((start - sb) % row) / 8) as u32;
    while at < u64::from(len) && y < height {
        let left = u64::from(len) - at;
        let rows = if x == 0 && bulk { (left / row).min(u64::from(height - y)) as u32 } else { 0 };
        if rows > 1 {
            out.push(WindowCopy { x: 0, y, width, rows, window_offset: at, bytes_per_row: Some(row as u32) });
            at += row * u64::from(rows);
            y += rows;
            continue;
        }
        let w = u64::from(width.saturating_sub(x)).min(left / 8) as u32;
        if w > 0 {
            out.push(WindowCopy { x, y, width: w, rows: 1, window_offset: at, bytes_per_row: None });
        }
        at += row - u64::from(x) * 8;
        y += 1;
        x = 0;
    }
    Some(Ok(out))
}


/// A raw 64-bit target a frame has rendered, as the window fill reads it:
/// `(base, width, height, pitch in texels)`.
pub type RawFillTarget = (u32, u32, u32, u32);


/// THE BYTES OF A WINDOW SPAN THE GPU FILL OVERWRITES, so nobody reads or uploads them first.
///
/// Every byte [`raw_window_fill_plan`] copies a target's texels over, for the guest span
/// `[addr, addr + len)` and every target of `targets` (the ones the fill would copy from: a
/// target the pass renders into is not one). Written to `out` as sorted, disjoint `[start, end)`
/// offsets relative to `addr`; a target the plan refuses contributes nothing, exactly as the fill
/// copies nothing from it.
///
/// The capture and the renderer both ask this of the SAME span - the one
/// [`per_draw_window_spans`] places - because the plan's texel-boundary test depends on where the
/// span starts: a window asked on its own could be "covered" where the span the renderer fills
/// is refused, and its bytes would then be zero where the guest's belong.
pub fn raw_window_fill_cover(addr: u32, len: u32, targets: &[RawFillTarget], out: &mut Vec<(u32, u32)>) {
    out.clear();
    for &(base, w, h, pitch) in targets {
        let Some(Ok(plan)) = raw_window_fill_plan(addr, len, base, w, h, pitch) else {
            continue;
        };
        for c in plan {
            let texels = u64::from(c.width) * 8;
            let rows = c.bytes_per_row.map_or(1, |_| u64::from(c.rows));
            let step = c.bytes_per_row.map_or(0, u64::from);
            for r in 0..rows {
                let s = c.window_offset + r * step;
                out.push((s as u32, (s + texels) as u32));
            }
        }
    }
    out.sort_unstable();
    out.dedup_by(|next, kept| {
        if next.0 <= kept.1 {
            kept.1 = kept.1.max(next.1);
            true
        } else {
            false
        }
    });
}


/// How a PER-DRAW window set is placed in its block: windows that overlap in guest memory, and
/// sit a whole number of words apart, share ONE span holding their union. Returns each span's
/// guest `[start, end)` in address order and, per window, the index of its span. `extents` is
/// each window's reach for the draw; a missing one is 0.
pub fn per_draw_window_spans(addrs: &[u32], extents: &[u32]) -> (Vec<(u64, u64)>, Vec<usize>) {
    let n = addrs.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| addrs[i]);
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let mut span_of = vec![0usize; n];
    for &i in &order {
        let (a, e) = (u64::from(addrs[i]), u64::from(extents.get(i).copied().unwrap_or(0)));
        match spans.last_mut() {
            Some(s) if a <= s.1 && (a - s.0) % 4 == 0 => s.1 = s.1.max(a + e),
            _ => spans.push((a, a + e)),
        }
        span_of[i] = spans.len() - 1;
    }
    (spans, span_of)
}


/// A whole scene reduced to general draws, in submission order. The runtime builds
/// it from a captured [`Scene`](vitars_core-side); [`the Vulkan renderer`] draws it.
#[derive(Clone, Debug, Default)]
pub struct RenderScene {
    /// Shader pairs the guest's patcher has named, for [`the Vulkan renderer`] to prepare
    /// before it encodes anything. `(vertex container bytes, fragment container bytes)`.
    ///
    /// See `capture::Scene::precompile`: the device patches pre-compiled USSE code at
    /// `sceGxmShaderPatcherCreateFragmentProgram`, which titles call behind a loading screen,
    /// while this recompiler has to produce WGSL and have a driver compile it. Doing that at the
    /// first DRAW is what puts 50-100 ms of pipeline building inside gameplay frames.
    pub precompile: std::sync::Arc<Vec<vitars_shader::PatcherPair>>,
    pub draws: Vec<GxmDraw>,
    /// This scene's render target, when the guest's colour surface was resolvable.
    pub target: Option<RttTarget>,
    /// Linear depth-normalization for the opaque (Mvp) draws: the shader maps each
    /// fragment's post-divide depth `d = c.z/c.w` to `clamp((d - depth_min) * depth_scale,
    /// 0, 1)` before the depth test. The guest's captured matrices produce `d` in an
    /// arbitrary, often huge range (hundreds to thousands, not a normalized [0,1]); the
    /// builder scans the visible opaque geometry and picks `depth_min`/`depth_scale` so the
    /// whole range maps linearly across the [0,1] depth buffer at full f32 precision. This
    /// preserves the software oracle's exact depth ORDERING (a monotonic map) while keeping
    /// enough resolution to separate, e.g., a vehicle from the ground it sits on - which a
    /// saturating squash loses when both sit at a large depth. `depth_scale == 0` means no
    /// opaque geometry (or a single depth plane): every opaque fragment maps to 0.
    pub depth_min: f32,
    pub depth_scale: f32,
    /// Where the guest's `SceGxmDepthStencilSurface` for this scene puts its depth samples,
    /// or 0 when the scene had none.
    ///
    /// A later pass that reads this scene's depth - a soft-particle fade, fog, SSAO - binds a
    /// texture at exactly this address. It is the ONLY thing that tells such a sample apart
    /// from one of the colour target, because a title allocates the two next to each other:
    /// on one retail racer the world's colour is at `0x89204aa0` and its depth 256 bytes later
    /// at `0x89204ba0`, so an address-RANGE match against the colour target claims it first
    /// and the pass reads a colour where it wanted a distance.
    pub depth_addr: u32,
    /// Where the guest's `SceGxmDepthStencilSurface` puts its STENCIL plane, when that is a
    /// separate plane (not the depth address); 0 otherwise. A later pass can sample it as a U8
    /// texture - a post pass masking by what the scene marked - and this address is the only
    /// thing that names it. See `the Vulkan renderer::convert_gxm_stencil`.
    pub stencil_addr: u32,
    /// Where a FORCE_LOAD scene loads its depth from: [`Self::depth_addr`] unless
    /// `sceGxmBeginSceneEx` named a separate load surface. The scene still STORES to
    /// `depth_addr`. See `the Vulkan renderer::load_saved_depth`.
    pub depth_load_addr: u32,
    /// The stencil value this scene's depth-stencil surface clears to - the low byte of its
    /// `backgroundControl`. Every pass starts its stencil there, as its depth starts at
    /// [`Self::depth_clear`].
    pub stencil_clear: u8,
    /// The depth this scene's depth-stencil surface clears to - its `backgroundDepth`
    /// (`sceGxmDepthStencilSurfaceSetBackgroundDepth`, 1.0 after `...Init`).
    ///
    /// MEASURED on a fighting title: every scene sets it to 0.0 and draws its world
    /// with `GREATER_EQUAL` - a REVERSED depth range. Cleared to a fixed 1.0, no surface could
    /// pass its test, the world target held only the always-pass light shafts, and the frame
    /// tone-mapped those into a flat cyan. `VITARS_GXM_BACKGROUND_DEPTH=0` is the arm back to
    /// the fixed 1.0.
    pub depth_clear: f32,
    /// The pixel extent a DEPTH-ONLY pass rasterises at, when this scene has no colour
    /// surface to take one from.
    ///
    /// A `SceGxmDepthStencilSurface` carries no width or height - it is a pointer, a stride
    /// and a format - so a scene that renders depth and no colour has nothing on it that
    /// says how big the pass is. Without a size such a pass cannot be given a target at all,
    /// which is why it used to be reported and skipped; and skipping it is only harmless
    /// while nothing samples the depth it was supposed to write.
    ///
    /// The extent comes from the draws' VIEWPORT, which is the guest's own statement of the
    /// pixel region it is drawing into. That is the same fallback
    /// [`Scene::adopt_viewport_extent`](vitars_core) already uses for a degenerate
    /// colour surface, and it is sound for the same reason - but it is still a derived
    /// number rather than one the guest wrote down, so a pass placed this way says so.
    pub depth_extent: Option<(u32, u32)>,
    /// The viewport-enabled draws of a depth-only pass did NOT all name the same rectangle, so
    /// [`Self::depth_extent`] is the largest of several rather than the one the guest stated.
    ///
    /// Carried separately because it is the only part of that extent worth reporting: an
    /// agreed extent is a measurement and needs no comment, while a disagreement means every
    /// later pass sampling this depth inherits a resolution no single draw asked for.
    pub depth_extent_ambiguous: bool,
    /// The depth-stencil surface's `zlsControl` word, 0 when the scene has none. Its
    /// FORCE_LOAD bit (0x2) makes the tiler LOAD the surface's depth and stencil from memory at
    /// the start of the scene, and FORCE_STORE (0x4) STORE them at the end - which is how a
    /// deferred renderer carries the depth its geometry pass wrote into a later pass that
    /// draws into a DIFFERENT colour target. See `the Vulkan renderer::depth_saved`.
    pub zls_control: u32,
}


/// A monotonic millisecond clock for the scene build and the renderer.
///
/// Here rather than inside `gxm` because the SCENE BUILD lives in another crate and is not part
/// of the renderer: a build phase that can only be timed by the renderer is a build phase whose
/// cost is unknown to the caller that pays it.
/// The patcher-time translation figures - see `vitars_shader::prelink_stats`.
pub use vitars_shader::prelink_stats;


/// Milliseconds on a monotonic clock since first call.
pub fn now_ms() -> f64 {
    use std::sync::OnceLock;
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1000.0
}


/// `SCE_GXM_TEXTURE_BASE_FORMAT_YUV420P2 >> 24`: 4:2:0 in two planes - a full-resolution
/// luma plane followed by one of interleaved chroma at half resolution in both axes. It is
/// what a video decoder writes and what a title binds to put a movie on screen.
///
/// It lives in this crate rather than beside the rest of the guest's format handling because
/// BOTH sides need it: the runtime decodes it, and this crate's uploader treats it
/// differently from every other RGBA8 texture (no mip chain - see `mips_for_texture`).
pub const GXM_BASE_FORMAT_YUV420P2: u32 = 0x90;

/// `SCE_GXM_TEXTURE_BASE_FORMAT_YUV420P3 >> 24`: 4:2:0 in three planes - luma, then
/// separate Cb and Cr planes at half resolution in both axes.
pub const GXM_BASE_FORMAT_YUV420P3: u32 = 0x91;

/// `SCE_GXM_TEXTURE_BASE_FORMAT_YUV422 >> 24`: packed 4:2:2, two bytes per texel, one
/// chroma pair shared by two horizontally adjacent luma samples. The swizzle names the
/// byte order (`YUYV`/`YVYU`/`UYVY`/`VYUY`) and the conversion slot.
pub const GXM_BASE_FORMAT_YUV422: u32 = 0x92;

#[cfg(test)]
mod tests {
    use super::{
        TexelSeam, TextureIdentityCounts, TextureIdentityEvent, color_format_to_texture_format,
        decode_wide_texel, f32_lane_to_byte, f32_to_half, half_lane_to_byte, half_to_f32,
        half_to_unorm2, half_to_unsigned_float, halves_to_se5, se5_lane_to_byte,
        se5_lane_to_half, small_float_lane_to_byte, snorm32_to_byte, snorm5_to_byte,
        snorm8_to_byte, unorm10_to_byte, unorm24_to_byte, unorm32_to_byte, unorm8_to_f32,
        unorm8_to_half,
        unorm8_to_unsigned_float, wide_base_format,
    };

    #[test]
    fn identity_counts_difference_and_saturate() {
        let mut counts = TextureIdentityCounts::default();
        counts.note(TextureIdentityEvent::SnapshotRestored);
        counts.note(TextureIdentityEvent::SnapshotRestored);
        counts.note(TextureIdentityEvent::PaletteRestored);
        counts.note(TextureIdentityEvent::MintedHistoryMiss);
        counts.hashed_bytes = 8192;
        let earlier = TextureIdentityCounts {
            snapshot_restored: 1,
            palette_minted: 5,
            hashed_bytes: 4096,
            ..TextureIdentityCounts::default()
        };
        assert_eq!(
            counts.since(earlier),
            TextureIdentityCounts {
                snapshot_restored: 1,
                palette_restored: 1,
                minted_history_miss: 1,
                hashed_bytes: 4096,
                ..TextureIdentityCounts::default()
            }
        );
        let mut total = earlier;
        total.add(counts.since(earlier));
        assert_eq!(total.snapshot_restored, 2);
        assert_eq!(total.palette_minted, 5);
        assert_eq!(total.hashed_bytes, 8192);
    }

    #[test]
    fn seam_table_widens_float_and_signed_only() {
        for base in [0x0b, 0x11, 0x12, 0x13, 0x19, 0x1a, 0x9a, 0x1b] {
            assert_eq!(TexelSeam::for_base_format(base), TexelSeam::Rgba16Float, "{base:#x}");
        }
        for base in [0x01, 0x06, 0x08, 0x0a, 0x0d, 0x10, 0x18, 0x1d, 0x99, 0x89, 0x8b] {
            assert_eq!(TexelSeam::for_base_format(base), TexelSeam::Rgba16Float, "{base:#x}");
            assert!(wide_base_format(base), "{base:#x}");
        }
        assert_eq!(TexelSeam::for_base_format(0x1e), TexelSeam::Rg32Float);
        // Unsigned, byte, depth and unsigned block formats
        // keep the byte seam and its gamma spelling.
        for base in [0x00, 0x0c, 0x0e, 0x0f, 0x15, 0x17, 0x1c, 0x1f, 0x88, 0x8a, 0x98] {
            assert_eq!(TexelSeam::for_base_format(base), TexelSeam::Rgba8, "{base:#x}");
            assert!(!wide_base_format(base), "{base:#x}");
        }
    }

    #[test]
    fn wide_decode_keeps_hdr_and_sign() {
        // F32 past one and below zero, unclamped.
        let lanes = decode_wide_texel(0x12, 0, &2.5f32.to_le_bytes()).unwrap();
        assert_eq!(lanes, [2.5, 0.0, 0.0, 1.0]);
        let lanes = decode_wide_texel(0x12, 0, &(-0.25f32).to_le_bytes()).unwrap();
        assert_eq!(lanes[0], -0.25);
        // S8S8S8S8 negative lanes keep their sign.
        let lanes = decode_wide_texel(0x0d, 0, &[0x80, 0xc0, 0x7f, 0x00]).unwrap();
        assert_eq!(lanes[0], -1.0);
        assert!((lanes[1] + 64.0 / 127.0).abs() < 1e-6);
        assert_eq!(lanes[2], 1.0);
        // SE5M9M9M9 past one under its shared exponent.
        let word = (20u32 << 27) | (256 << 18) | (128 << 9) | 64;
        let lanes = decode_wide_texel(0x19, 0, &word.to_le_bytes()).unwrap();
        assert!(lanes[0] > 0.0 && lanes[2] > 1.0, "{lanes:?}");
        assert_eq!(lanes[3], 1.0);
        // Selector routing: SWIZZLE1 RRRR, S5S5U6 swap.
        let lanes = decode_wide_texel(0x01, 3, &[0x7f]).unwrap();
        assert_eq!(lanes, [1.0; 4]);
        assert!(decode_wide_texel(0x0c, 0, &[1, 2, 3, 4]).is_none());
    }

    #[test]
    fn colour_format_mapping_names_exact_and_fallback_spellings() {
        // F11F11F10 and U2F10F10F10, selector carried across.
        assert_eq!(
            color_format_to_texture_format(0x2100_0000),
            (0x1A00_0000, true)
        );
        assert_eq!(
            color_format_to_texture_format(0x4110_0000),
            (0x9A00_1000, true)
        );
        // A one-component swizzle does not carry: the base
        // geometry stands, the mapping is not exact.
        assert_eq!(
            color_format_to_texture_format(0xF010_0000),
            (0x0B00_0000, false)
        );
        // An unmapped base falls back to the sizable format.
        assert_eq!(
            color_format_to_texture_format(0x2000_0000),
            (0x0C00_0000, false)
        );
    }

    #[test]
    fn half_to_f32_spells_every_half_bit_exact() {
        // The arithmetic spelling this replaces, as oracle:
        // every one of the 65,536 halves, NaN payload and
        // signed zero included, lands on the same f32 bits.
        for h in 0..=u16::MAX {
            let sign = (h >> 15) & 1;
            let exp = ((h >> 10) & 0x1f) as i32;
            let mant = (h & 0x3ff) as f32;
            let v = if exp == 0 {
                mant * 2f32.powi(-24)
            } else if exp == 0x1f {
                if h & 0x3ff == 0 { f32::INFINITY } else { f32::NAN }
            } else {
                (mant / 1024.0 + 1.0) * 2f32.powi(exp - 15)
            };
            let want = if sign == 1 { -v } else { v };
            assert_eq!(half_to_f32(h).to_bits(), want.to_bits(), "{h:#06x}");
        }
    }

    #[test]
    fn half_lanes_spell_every_half_as_the_widening_did() {
        // The widening spelling this replaces, as oracle:
        // every one of the 65,536 halves through f32 and
        // the small-float narrowing, both mantissa widths
        // and the 2-bit alpha, NaN, infinity, subnormal
        // and signed zero included, lands on the same lane.
        let unsigned_float = |v: f32, mant: u32| {
            if v.is_nan() || v <= 0.0 {
                return 0;
            }
            let max_finite = (30 << mant) | ((1 << mant) - 1);
            let bits = v.to_bits();
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let frac = bits & 0x7f_ffff;
            let (full, shift) = if exp >= 1 {
                ((exp as u32) << 23 | frac, 23 - mant)
            } else {
                let s = (23 - mant) as i32 + 1 - exp;
                if s >= 32 {
                    return 0;
                }
                (frac | 0x80_0000, s as u32)
            };
            ((full + (1 << (shift - 1))) >> shift).min(max_finite)
        };
        for h in 0..=u16::MAX {
            let v = half_to_f32(h);
            for mant in [5, 6] {
                assert_eq!(
                    half_to_unsigned_float(h, mant),
                    unsigned_float(v, mant),
                    "{h:#06x} mant {mant}"
                );
            }
            let want = ((v.clamp(0.0, 1.0) * 3.0).round() as u32) & 3;
            assert_eq!(half_to_unorm2(h), want, "{h:#06x} alpha");
        }
    }

    #[test]
    fn se5_spells_every_lane_as_the_float_search_did() {
        // The widening and exponent search this replaces,
        // as oracle: every one of the 65,536 halves in
        // every lane position, alone and beside companions
        // at the subnormal, unit, saturation and
        // non-finite thresholds, lands on the same word.
        let search = |lanes: [f32; 3]| {
            for exp in 0..=31u32 {
                let scale = f32::from_bits((151 - exp) << 23);
                let m = lanes.map(|v| (v.max(0.0) * scale).round() as u32);
                if m.iter().all(|m| *m <= 0x1ff) {
                    return (exp << 27) | (m[2] << 18) | (m[1] << 9) | m[0];
                }
            }
            (31 << 27) | (0x1ff << 18) | (0x1ff << 9) | 0x1ff
        };
        let companions = [
            0x0000, 0x0001, 0x03ff, 0x0400, 0x1400, 0x3400, 0x3800, 0x3c00, 0x5800, 0x7bff,
            0x7c00, 0x7e00,
        ];
        for h in 0..=u16::MAX {
            for lanes in [[h, 0, 0], [0, h, 0], [0, 0, h]] {
                assert_eq!(
                    halves_to_se5(lanes),
                    search(lanes.map(half_to_f32)),
                    "{lanes:04x?}"
                );
            }
            for &c in &companions {
                for lanes in [[h, c, c >> 1], [c, h, 0x3c00], [0x8000 | (h & 0x7fff), c, h]] {
                    assert_eq!(
                        halves_to_se5(lanes),
                        search(lanes.map(half_to_f32)),
                        "{lanes:04x?}"
                    );
                }
            }
        }
        // Every exponent field against every mantissa
        // boundary, both signs, in structured triples.
        let mut values = Vec::new();
        for e in 0..=31u16 {
            for mant in [0u16, 1, 255, 256, 511, 512, 767, 1023] {
                values.push((e << 10) | mant);
                values.push(0x8000 | (e << 10) | mant);
            }
        }
        for &a in &values {
            for &b in &values {
                for lanes in [[a, b, a ^ b & 0x7fff], [a, b, 0x3c00]] {
                    assert_eq!(
                        halves_to_se5(lanes),
                        search(lanes.map(half_to_f32)),
                        "{lanes:04x?}"
                    );
                }
            }
        }
        // The decode whole: every mantissa under every
        // shared exponent, against the float widening
        // rounded to half and the clamped byte.
        for exp in 0..=31u32 {
            for mantissa in 0..=0x1ffu32 {
                let v = mantissa as f32 * f32::from_bits((exp + 103) << 23);
                assert_eq!(
                    se5_lane_to_half(mantissa, exp),
                    f32_to_half(v),
                    "mantissa {mantissa} exp {exp}"
                );
                assert_eq!(
                    se5_lane_to_byte(mantissa, exp),
                    (v.clamp(0.0, 1.0) * 255.0).round() as u8,
                    "mantissa {mantissa} exp {exp}"
                );
            }
        }
    }
    #[test]
    fn packed_float_byte_spelling_matches_float_decode_and_encode() {
        // The float spellings this replaces, as oracle:
        // every packed lane value at both mantissa widths
        // clamped to the byte, and every byte encoded to
        // a half, an f32 and both small-float widths
        // through the division by 255.
        let small = |bits: u32, mant: u32| -> f32 {
            let exp = bits >> mant;
            let frac = bits & ((1 << mant) - 1);
            let scale = (1u32 << mant) as f32;
            if exp == 0 {
                frac as f32 / scale * f32::from_bits(113 << 23)
            } else {
                (1.0 + frac as f32 / scale) * f32::from_bits((exp + 112) << 23)
            }
        };
        for mant in [5, 6] {
            for bits in 0..(1u32 << (mant + 5)) {
                assert_eq!(
                    small_float_lane_to_byte(bits, mant),
                    (small(bits, mant).clamp(0.0, 1.0) * 255.0).round() as u8,
                    "bits {bits:#x} mant {mant}"
                );
            }
        }
        let unsigned_float = |v: f32, mant: u32| {
            if v.is_nan() || v <= 0.0 {
                return 0;
            }
            let max_finite = (30 << mant) | ((1 << mant) - 1);
            let bits = v.to_bits();
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let frac = bits & 0x7f_ffff;
            let (full, shift) = if exp >= 1 {
                ((exp as u32) << 23 | frac, 23 - mant)
            } else {
                let s = (23 - mant) as i32 + 1 - exp;
                if s >= 32 {
                    return 0;
                }
                (frac | 0x80_0000, s as u32)
            };
            ((full + (1 << (shift - 1))) >> shift).min(max_finite)
        };
        for c in 0..=255u8 {
            let v = c as f32 / 255.0;
            assert_eq!(unorm8_to_half(c), f32_to_half(v), "byte {c} half");
            assert_eq!(unorm8_to_f32(c).to_bits(), v.to_bits(), "byte {c} f32");
            for mant in [5, 6] {
                assert_eq!(
                    unorm8_to_unsigned_float(c, mant),
                    unsigned_float(v, mant),
                    "byte {c} mant {mant}"
                );
            }
        }
    }

    #[test]
    fn byte_lane_spellings_match_float_decode() {
        // The float spellings this replaces, as oracle:
        // every half, 10-bit, 5-bit signed and 8-bit
        // signed lane clamped to the byte, every
        // 24-bit depth through its
        // quotient, and the 32-bit lanes at every byte
        // midpoint, every exponent and mantissa boundary
        // and a deterministic sweep, where the f32
        // conversion and product roundings are
        // observable.
        let clamp_byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        for h in 0..=u16::MAX {
            assert_eq!(half_lane_to_byte(h), clamp_byte(half_to_f32(h)), "{h:#06x} half");
        }
        for lane in 0..1024u32 {
            assert_eq!(
                unorm10_to_byte(lane),
                (lane as f32 / 1023.0 * 255.0).round() as u8,
                "lane {lane} unorm10"
            );
        }
        for lane in 0..32u32 {
            let signed = if lane & 0x10 != 0 {
                lane as i32 - 32
            } else {
                lane as i32
            };
            assert_eq!(
                snorm5_to_byte(lane),
                (((signed as f32 / 15.0).clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8,
                "lane {lane} snorm5"
            );
        }
        for byte in 0..=u8::MAX {
            assert_eq!(
                snorm8_to_byte(byte),
                (((byte as i8) as f32 / 127.0).max(0.0) * 255.0).round() as u8,
                "byte {byte} snorm8"
            );
        }
        for depth in 0..1 << 24u32 {
            assert_eq!(
                unorm24_to_byte(depth),
                (depth as f32 / 16_777_215.0 * 255.0).round() as u8,
                "depth {depth} unorm24"
            );
        }
        let check32 = |raw: u32| {
            assert_eq!(
                f32_lane_to_byte(raw),
                clamp_byte(f32::from_bits(raw)),
                "{raw:#010x} f32"
            );
            assert_eq!(
                unorm32_to_byte(raw),
                clamp_byte(raw as f32 / u32::MAX as f32),
                "{raw:#010x} unorm32"
            );
            assert_eq!(
                snorm32_to_byte(raw),
                clamp_byte(((raw as i32) as f32 / i32::MAX as f32).max(0.0)),
                "{raw:#010x} snorm32"
            );
        };
        // Every byte midpoint, in each lane's own units,
        // with the values either side of it.
        for k in 0..255u64 {
            let mid = ((2 * k + 1) as f32 / 510.0).to_bits();
            for d in -8192i64..8192 {
                check32((mid as i64 + d) as u32);
            }
            for scale in [31u32, 32] {
                let centre = (2 * k + 1) * (1u64 << scale) / 510;
                for d in -8192i64..8192 {
                    let raw = centre as i64 + d;
                    if (0..1i64 << 32).contains(&raw) {
                        check32(raw as u32);
                    }
                }
            }
        }
        for exp in 0..256u32 {
            for mant in [0, 1, 2, 0x40_0000, 0x7f_fffe, 0x7f_ffff, 0x12_3456] {
                for sign in [0, 1 << 31] {
                    check32(sign | (exp << 23) | mant);
                }
            }
        }
        let mut state = 0x1234_5678u32;
        for _ in 0..1_000_000 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            check32(state);
        }
    }
}
