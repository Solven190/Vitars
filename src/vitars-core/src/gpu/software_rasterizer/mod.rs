//! A software rasterizer over the captured GXM stream: the first, blob-free way
//! to turn a recorded scene into pixels. It is a fixed-function equivalent of the
//! cube's (placeholder) shaders - transform each vertex position by the captured
//! MVP uniform, interpolate the per-vertex color, depth-test - which is exactly
//! what the real vertex/fragment programs would do. No Sony shader blob needed.
//!
//! This is the CPU reference. A wgpu backend over the same capture comes later;
//! keeping this pure and engine-agnostic makes it the oracle for that.

use crate::capture::Draw;

/// An RGBA8 image.
pub struct Framebuffer {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Framebuffer {
    pub(super) fn new(width: u32, height: u32, clear: [u8; 4]) -> Self {
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for _ in 0..width * height {
            rgba.extend_from_slice(&clear);
        }
        Framebuffer {
            width,
            height,
            rgba,
        }
    }

    /// Count of pixels not equal to `clear` (how much got drawn).
    pub fn drawn_pixels(&self, clear: [u8; 4]) -> usize {
        self.rgba.chunks(4).filter(|p| *p != clear).count()
    }

    /// Box-downsample by an integer `factor` (supersample resolve): each output pixel is
    /// the average of its `factor x factor` source block. This is how the renderer turns a
    /// scene rasterized at `factor`x resolution into an antialiased final frame - averaging
    /// resolves the geometric aliasing of a heavily-tessellated mesh (dozens of sub-pixel
    /// triangles per final pixel, e.g. a distant vehicle) and coincident-panel z-fighting
    /// into smooth pixels, the same edge/coverage integration hardware MSAA gives. `factor`
    /// == 1 returns an identical image. A remainder row/column (source size not a multiple of
    /// factor) is ignored, so callers should rasterize at exactly `factor * out` dimensions.
    pub fn downsampled(&self, factor: u32) -> Framebuffer {
        if factor <= 1 {
            return Framebuffer {
                width: self.width,
                height: self.height,
                rgba: self.rgba.clone(),
            };
        }
        let ow = self.width / factor;
        let oh = self.height / factor;
        let mut rgba = Vec::with_capacity((ow * oh * 4) as usize);
        let inv = factor * factor;
        for oy in 0..oh {
            for ox in 0..ow {
                let mut acc = [0u32; 4];
                for sy in 0..factor {
                    let row = ((oy * factor + sy) * self.width + ox * factor) as usize * 4;
                    for sx in 0..factor as usize {
                        let p = row + sx * 4;
                        acc[0] += self.rgba[p] as u32;
                        acc[1] += self.rgba[p + 1] as u32;
                        acc[2] += self.rgba[p + 2] as u32;
                        acc[3] += self.rgba[p + 3] as u32;
                    }
                }
                rgba.extend_from_slice(&[
                    (acc[0] / inv) as u8,
                    (acc[1] / inv) as u8,
                    (acc[2] / inv) as u8,
                    (acc[3] / inv) as u8,
                ]);
            }
        }
        Framebuffer {
            width: ow,
            height: oh,
            rgba,
        }
    }

    /// Bilinearly scale to `(w, h)` - what the display controller does to a framebuffer
    /// smaller than the panel.
    ///
    /// A title is free to render its front end at a fraction of the panel and declare that
    /// smaller buffer to `sceDisplaySetFrameBuf`; the hardware stretches it. Returning the
    /// image unscaled puts the whole screen in a corner, so this is not a refinement, it is
    /// the difference between the picture and a corner of it.
    ///
    /// Bilinear rather than nearest because the hardware filters: a nearest-neighbour 1.5x
    /// of a 640-wide image doubles every other column, which is a visible comb on text and
    /// is not what the device shows. Same size in and out returns a copy and touches
    /// nothing, so every title that already declares the panel is unaffected.
    pub fn scaled_to(&self, w: u32, h: u32) -> Framebuffer {
        if (w, h) == (self.width, self.height) {
            return Framebuffer {
                width: w,
                height: h,
                rgba: self.rgba.clone(),
            };
        }
        assert!(
            w > 0 && h > 0 && self.width > 0 && self.height > 0,
            "empty framebuffer scale"
        );
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        // Sample at pixel CENTRES, so the scale does not shift the image by half a texel -
        // a half-pixel offset on a 2D front end is a visibly soft edge on every glyph.
        let sx = self.width as f32 / w as f32;
        let sy = self.height as f32 / h as f32;
        for oy in 0..h {
            let fy = ((oy as f32 + 0.5) * sy - 0.5).max(0.0);
            let y0 = fy as u32;
            let y1 = (y0 + 1).min(self.height - 1);
            let ty = fy - y0 as f32;
            for ox in 0..w {
                let fx = ((ox as f32 + 0.5) * sx - 0.5).max(0.0);
                let x0 = fx as u32;
                let x1 = (x0 + 1).min(self.width - 1);
                let tx = fx - x0 as f32;
                let (a, b, c, d) = (
                    self.pixel(x0, y0),
                    self.pixel(x1, y0),
                    self.pixel(x0, y1),
                    self.pixel(x1, y1),
                );
                let mut out = [0u8; 4];
                for k in 0..4 {
                    let top = a[k] as f32 + (b[k] as f32 - a[k] as f32) * tx;
                    let bot = c[k] as f32 + (d[k] as f32 - c[k] as f32) * tx;
                    out[k] = (top + (bot - top) * ty).round().clamp(0.0, 255.0) as u8;
                }
                rgba.extend_from_slice(&out);
            }
        }
        Framebuffer {
            width: w,
            height: h,
            rgba,
        }
    }

    /// The RGBA color at `(x, y)`.
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * self.width + x) * 4) as usize;
        [
            self.rgba[i],
            self.rgba[i + 1],
            self.rgba[i + 2],
            self.rgba[i + 3],
        ]
    }

    /// Encode as a PNG (8-bit RGBA). Self-contained: uncompressed DEFLATE (stored
    /// blocks) so there is no compression dependency. Fine for reference dumps.
    pub fn to_png(&self) -> Vec<u8> {
        rgba_to_png(self.width, self.height, &self.rgba)
    }
}

/// Encode a tightly-packed RGBA8 image to PNG bytes (8-bit, no filter, stored deflate).
/// The blob-free image sink shared by [`Framebuffer::to_png`] and diagnostics that want to
/// write a decoded texture to disk (e.g. inspecting the albedo a draw sampled).
pub fn rgba_to_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let row_bytes = (width * 4) as usize;
    let mut raw = Vec::with_capacity(rgba.len() + height as usize);
    for y in 0..height as usize {
        raw.push(0); // filter: None
        let row = y * row_bytes;
        raw.extend_from_slice(&rgba[row..row + row_bytes]);
    }
    let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit, RGBA, deflate, no filter, no interlace
    write_chunk(&mut png, b"IHDR", &ihdr);
    write_chunk(&mut png, b"IDAT", &zlib_stored(&raw));
    write_chunk(&mut png, b"IEND", &[]);
    png
}

/// Decode a PNG written by [`rgba_to_png`] back to `(width, height, rgba)`.
///
/// Deliberately narrow: it reads 8-bit RGBA, non-interlaced, filter-0 rows out of
/// stored (uncompressed) DEFLATE - exactly and only what this module writes. That
/// is enough for every consumer that exists (tools which montage, diff or measure
/// screenshots THIS emulator produced) and it keeps a general PNG/zlib decoder out
/// of the dependency set. Anything else is an ERROR naming what it found, never a
/// silent partial decode: a tool that quietly renders half an image is worse than
/// one that stops.
pub fn png_to_rgba(png: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if png.len() < 8 || png[..8] != [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        return Err("not a PNG (bad signature)".into());
    }
    let mut pos = 8;
    let (mut width, mut height) = (0u32, 0u32);
    let mut idat = Vec::new();
    let mut saw_ihdr = false;
    while pos + 8 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let kind = &png[pos + 4..pos + 8];
        let body_at = pos + 8;
        let end = body_at.checked_add(len).ok_or("chunk length overflow")?;
        if end + 4 > png.len() {
            return Err(format!("truncated {} chunk", String::from_utf8_lossy(kind)));
        }
        let body = &png[body_at..end];
        match kind {
            b"IHDR" => {
                if len < 13 {
                    return Err("short IHDR".into());
                }
                width = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                height = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                let (depth, color, comp, filter, interlace) =
                    (body[8], body[9], body[10], body[11], body[12]);
                if (depth, color, comp, filter, interlace) != (8, 6, 0, 0, 0) {
                    return Err(format!(
                        "unsupported PNG: depth={depth} color={color} compression={comp} filter={filter} interlace={interlace} (only 8-bit RGBA, non-interlaced)"
                    ));
                }
                saw_ihdr = true;
            }
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        pos = end + 4;
    }
    if !saw_ihdr {
        return Err("no IHDR chunk".into());
    }
    let raw = zlib_stored_inflate(&idat)?;
    let row_bytes = width as usize * 4;
    let expect = (row_bytes + 1) * height as usize;
    if raw.len() != expect {
        return Err(format!(
            "image data is {} bytes, expected {expect}",
            raw.len()
        ));
    }
    let mut rgba = Vec::with_capacity(row_bytes * height as usize);
    for y in 0..height as usize {
        let at = y * (row_bytes + 1);
        if raw[at] != 0 {
            return Err(format!(
                "row {y} uses filter {} (only filter 0 is supported)",
                raw[at]
            ));
        }
        rgba.extend_from_slice(&raw[at + 1..at + 1 + row_bytes]);
    }
    Ok((width, height, rgba))
}

/// Undo [`zlib_stored`]: read a zlib stream made only of stored DEFLATE blocks.
pub(super) fn zlib_stored_inflate(z: &[u8]) -> Result<Vec<u8>, String> {
    if z.len() < 2 {
        return Err("zlib stream too short".into());
    }
    let mut out = Vec::new();
    let mut i = 2; // skip the 2-byte zlib header
    loop {
        if i + 5 > z.len() {
            return Err("truncated DEFLATE block header".into());
        }
        let header = z[i];
        if header & 0x06 != 0 {
            return Err(format!(
                "DEFLATE block type {} is compressed (this decoder reads only stored blocks)",
                (header >> 1) & 3
            ));
        }
        let final_block = header & 1 == 1;
        let n = u16::from_le_bytes([z[i + 1], z[i + 2]]) as usize;
        let inv = u16::from_le_bytes([z[i + 3], z[i + 4]]);
        if inv != !(n as u16) {
            return Err("stored block length check failed".into());
        }
        let at = i + 5;
        if at + n > z.len() {
            return Err("truncated stored block".into());
        }
        out.extend_from_slice(&z[at..at + n]);
        i = at + n;
        if final_block {
            return Ok(out);
        }
    }
}

/// Append a PNG chunk (length, type, data, CRC32).
pub(super) fn write_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc = Crc32::new();
    crc.update(kind);
    crc.update(data);
    out.extend_from_slice(&crc.finish().to_be_bytes());
}

/// Wrap `data` in a zlib stream using only stored (uncompressed) DEFLATE blocks.
pub(super) fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01]; // zlib header, no compression
    let mut i = 0;
    while i < data.len() || data.is_empty() {
        let n = (data.len() - i).min(0xFFFF);
        let final_block = i + n >= data.len();
        out.push(if final_block { 1 } else { 0 });
        out.extend_from_slice(&(n as u16).to_le_bytes());
        out.extend_from_slice(&(!(n as u16)).to_le_bytes());
        out.extend_from_slice(&data[i..i + n]);
        i += n;
        if final_block {
            break;
        }
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// Adler-32 checksum (zlib trailer).
pub(super) fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// CRC-32 (PNG chunk checksum).
pub(super) struct Crc32 {
    value: u32,
}

impl Crc32 {
    pub(super) fn new() -> Self {
        Crc32 { value: 0xFFFF_FFFF }
    }
    pub(super) fn update(&mut self, data: &[u8]) {
        for &byte in data {
            self.value ^= byte as u32;
            for _ in 0..8 {
                let mask = (self.value & 1).wrapping_neg();
                self.value = (self.value >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }
    pub(super) fn finish(self) -> u32 {
        !self.value
    }
}

/// GXM vertex attribute formats we decode (`SceGxmAttributeFormat`).
pub(super) const FORMAT_U8N: u8 = 4;
pub(super) const FORMAT_F16: u8 = 8;
pub(super) const FORMAT_F32: u8 = 9;

/// A vertex pulled out of the stream in its native form: the raw position lanes
/// (object space for the 3D path, screen pixels or NDC for the 2D path), plus the
/// texcoord and per-vertex color the fragment stage needs. Projection to the screen
/// happens per draw in [`render_scene`] according to the draw's [`Space`].
pub(super) struct Vertex {
    pos: [f32; 3],
    uv: [f32; 2],
    color: [u8; 4],
    /// Object-space vertex normal (unit-ish), or `[0,0,0]` when the mesh carries none. The
    /// lit-material path brings it into world space (via the draw's model-to-world matrix)
    /// for the directional-light N.L term.
    normal: [f32; 3],
}

/// The coordinate space a draw's vertex positions live in - i.e. what the guest's
/// (unavailable) vertex program would have done. We recover the intent from the
/// vertex layout, which is the premise of this capture-based fixed-function
/// renderer:
/// - `Mvp`: object space transformed by a captured 4x4 MVP uniform (the 3D cube).
/// - `Ndc`: clip coordinates emitted directly, in [-1, 1] (a fullscreen pass).
/// - `Pixel`: screen pixels in [0, surface] with Y down (2D sprite quads, whose
///   vertex program bakes the pixel-to-clip transform for the render target).
pub(super) enum Space {
    Mvp([f32; 16]),
    Ndc,
    Pixel,
}

/// How a draw's interleaved vertex maps to position / texcoord / color, resolved
/// once per draw from its GXM attribute list. Position is the lowest-offset float
/// attribute; a second float2 attribute is the texcoord; a normalized-u8 attribute
/// is the color.
#[derive(Clone, Copy)]
pub(super) struct Layout {
    pos_off: usize,
    pos_comps: usize,
    pos_fmt: u8,
    uv_off: Option<usize>,
    uv_fmt: u8,
    color_off: Option<usize>,
    /// The vertex normal attribute (byte offset + float format), for lighting. It is the
    /// lowest-offset >= 3-component float attribute that is NOT the position - the universal
    /// interleaved layout puts the normal right after the position (`pos, normal, [tangent],
    /// uv, color`). `None` when the mesh carries no such attribute (unlit / 2D geometry).
    normal_off: Option<usize>,
    normal_fmt: u8,
}

/// Whether an attribute format is a float lane the position/texcoord path decodes:
/// F32 (`9`) or F16 half-float (`8`). 3D meshes commonly store UV/normal as F16.
pub(super) fn is_float_fmt(fmt: u8) -> bool {
    fmt == FORMAT_F32 || fmt == FORMAT_F16
}

pub(super) fn layout_of(d: &Draw) -> Layout {
    // Float-lane attributes (F32 or F16), sorted by byte offset. The lowest-offset one
    // with >= 3 components is the position; a 2-component float attribute is the
    // texcoord (pos.xyz + uv.xy - the universal mesh layout, and pos.xy + uv.xy for a
    // 2D sprite). Formats are tracked per lane so an F16 texcoord decodes correctly.
    let mut floats: Vec<(usize, usize, u8)> = d
        .attributes
        .iter()
        .filter(|a| is_float_fmt(a.format) && a.component_count >= 2)
        .map(|a| (a.offset as usize, a.component_count as usize, a.format))
        .collect();
    floats.sort_unstable();
    // Position: the first attribute with >= 3 components, else the first of any.
    let pos = floats
        .iter()
        .find(|(_, c, _)| *c >= 3)
        .or_else(|| floats.first());
    let (pos_off, pos_comps, pos_fmt) = pos.copied().unwrap_or((0, 3, FORMAT_F32));
    // Texcoord: prefer a dedicated 2-component attribute (the classic pos.xyz + uv.xy
    // layout); otherwise fall back to the lowest-offset non-position float attribute
    // with >= 2 components, using its first two lanes. This title's world meshes pack
    // the texcoord as the xy of a float4 (uv + an unused pair), so a strict comp==2
    // match would miss it and draw the geometry untextured (a flat white fill).
    let uv = floats
        .iter()
        .find(|(o, c, _)| *c == 2 && *o != pos_off)
        .or_else(|| floats.iter().find(|(o, c, _)| *c >= 2 && *o != pos_off));
    let (uv_off, uv_fmt) = match uv {
        Some((o, _, f)) => (Some(*o), *f),
        None => (None, FORMAT_F32),
    };
    let color_off = d
        .attributes
        .iter()
        .find(|a| a.format == FORMAT_U8N && a.component_count >= 3)
        .map(|a| a.offset as usize);
    // Normal: the lowest-offset >= 3-component float attribute that is not the position
    // (position is `floats[0]` after the sort; the normal is the next such attribute).
    let (normal_off, normal_fmt) = match floats.iter().find(|(o, c, _)| *c >= 3 && *o != pos_off) {
        Some((o, _, f)) => (Some(*o), *f),
        None => (None, FORMAT_F32),
    };
    Layout {
        pos_off,
        pos_comps,
        pos_fmt,
        uv_off,
        uv_fmt,
        color_off,
        normal_off,
        normal_fmt,
    }
}

/// Decode an IEEE-754 half-float (F16) to f32.
pub fn half_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as f32;
    let v = if exp == 0 {
        mant * 2f32.powi(-24)
    } else if exp == 0x1f {
        if h & 0x3ff == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (mant / 1024.0 + 1.0) * 2f32.powi(exp - 15)
    };
    if sign == 1 { -v } else { v }
}

/// Encode an f32 as an IEEE-754 half-float (F16), round-to-nearest-even, with overflow
/// saturating to infinity and underflow going through the subnormal range.
///
/// The inverse of [`half_to_f32`], and needed wherever the GUEST hands over a float that the
/// hardware stores at half width - `sceGxmSetUniformDataF` writing an F16-declared uniform is
/// the case that matters: the shader reads that register back as two packed halves.
pub fn f32_to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        // Inf/NaN. A NaN must stay a NaN, so keep a non-zero mantissa.
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00; // overflows the half range
    }
    if e <= 0 {
        // Subnormal (or zero): shift the implicit leading 1 into the mantissa.
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        // Round to nearest, ties to even, on the bit shifted out.
        let round = u32::from(
            (m >> (shift - 1)) & 1 == 1 && (m & ((1 << (shift - 1)) - 1) != 0 || half & 1 == 1),
        );
        return sign | (half + round) as u16;
    }
    let half = ((e as u32) << 10) | (mant >> 13);
    let round = u32::from(mant & 0x1000 != 0 && (mant & 0x0fff != 0 || half & 1 == 1));
    sign | (half + round) as u16
}

/// Multiply column-major 4x4 `m` by the column vector `(x, y, z, 1)`.
pub(super) fn transform(m: &[f32; 16], x: f32, y: f32, z: f32) -> [f32; 4] {
    [
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
        m[3] * x + m[7] * y + m[11] * z + m[15],
    ]
}

/// Decode vertex `i` from a draw's interleaved buffer into raw lanes (position,
/// texcoord, color) per the resolved [`Layout`]. Projection is deferred to the
/// caller, which knows the draw's [`Space`].
pub(super) fn decode_vertex(d: &Draw, layout: &Layout, i: usize) -> Vertex {
    let stride = d.vertex_stride.max(1) as usize;
    let base = i * stride;
    // Read one lane as F32 (4 bytes) or F16 (2 bytes) per the attribute's format, so
    // an F16-packed position or texcoord decodes to the right value. `stride_of` is the
    // per-lane byte step (4 for F32, 2 for F16).
    let lane = |off: usize, fmt: u8| -> f32 {
        let o = base + off;
        if fmt == FORMAT_F16 {
            if o + 2 <= d.vertices.len() {
                half_to_f32(u16::from_le_bytes([d.vertices[o], d.vertices[o + 1]]))
            } else {
                0.0
            }
        } else if o + 4 <= d.vertices.len() {
            f32::from_le_bytes([
                d.vertices[o],
                d.vertices[o + 1],
                d.vertices[o + 2],
                d.vertices[o + 3],
            ])
        } else {
            0.0
        }
    };
    let pstep = if layout.pos_fmt == FORMAT_F16 { 2 } else { 4 };
    let px = lane(layout.pos_off, layout.pos_fmt);
    let py = lane(layout.pos_off + pstep, layout.pos_fmt);
    let pz = if layout.pos_comps >= 3 {
        lane(layout.pos_off + 2 * pstep, layout.pos_fmt)
    } else {
        0.0
    };
    let ustep = if layout.uv_fmt == FORMAT_F16 { 2 } else { 4 };
    let uv = match layout.uv_off {
        Some(o) => [lane(o, layout.uv_fmt), lane(o + ustep, layout.uv_fmt)],
        None => [0.0, 0.0],
    };
    let color = match layout.color_off {
        Some(o) => {
            let c = base + o;
            if c + 4 <= d.vertices.len() {
                [
                    d.vertices[c],
                    d.vertices[c + 1],
                    d.vertices[c + 2],
                    d.vertices[c + 3],
                ]
            } else {
                [255, 255, 255, 255]
            }
        }
        None => [255, 255, 255, 255],
    };
    let normal = match layout.normal_off {
        Some(o) => {
            let nstep = if layout.normal_fmt == FORMAT_F16 {
                2
            } else {
                4
            };
            [
                lane(o, layout.normal_fmt),
                lane(o + nstep, layout.normal_fmt),
                lane(o + 2 * nstep, layout.normal_fmt),
            ]
        }
        None => [0.0, 0.0, 0.0],
    };
    Vertex {
        pos: [px, py, pz],
        uv,
        color,
        normal,
    }
}

/// Just the POSITION of vertex `i`, decoded exactly as [`decode_vertex`] decodes it.
///
/// For a draw that will be rendered with the guest's recompiled shaders, the canonical
/// vertex is dead (see `gxp_only`) and the only thing the per-vertex walk still produces
/// is the opaque depth RANGE - which reads the position and nothing else. Decoding the
/// uv, colour and normal for it is per-vertex work on a race frame's several hundred
/// thousand vertices, thrown away immediately.
pub(super) fn decode_vertex_pos(d: &Draw, layout: &Layout, i: usize) -> [f32; 3] {
    let stride = d.vertex_stride.max(1) as usize;
    let base = i * stride;
    let lane = |off: usize, fmt: u8| -> f32 {
        let o = base + off;
        if fmt == FORMAT_F16 {
            if o + 2 <= d.vertices.len() {
                half_to_f32(u16::from_le_bytes([d.vertices[o], d.vertices[o + 1]]))
            } else {
                0.0
            }
        } else if o + 4 <= d.vertices.len() {
            f32::from_le_bytes([
                d.vertices[o],
                d.vertices[o + 1],
                d.vertices[o + 2],
                d.vertices[o + 3],
            ])
        } else {
            0.0
        }
    };
    let pstep = if layout.pos_fmt == FORMAT_F16 { 2 } else { 4 };
    [
        lane(layout.pos_off, layout.pos_fmt),
        lane(layout.pos_off + pstep, layout.pos_fmt),
        if layout.pos_comps >= 3 {
            lane(layout.pos_off + 2 * pstep, layout.pos_fmt)
        } else {
            0.0
        },
    ]
}

/// Transform an object-space normal by the model-to-world matrix's upper 3x3 (column-major)
/// and normalize. Car/world parts use near-uniform scale, so the plain 3x3 (not the
/// inverse-transpose) is faithful. A zero/degenerate result falls back to `[0,1,0]` (up).
pub(super) fn world_normal(n: [f32; 3], world: &[f32; 16]) -> [f32; 3] {
    let x = world[0] * n[0] + world[4] * n[1] + world[8] * n[2];
    let y = world[1] * n[0] + world[5] * n[1] + world[9] * n[2];
    let z = world[2] * n[0] + world[6] * n[1] + world[10] * n[2];
    let len = (x * x + y * y + z * z).sqrt();
    if len > 1e-6 {
        [x / len, y / len, z / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// The lit fragment colour for an opaque 3D draw: the standard forward-lit material the real
/// fragment programs run - `albedo * tint`, lit by one directional light (`saturate(N.L) *
/// light_col`) plus a flat `ambient` term - then scaled by scene `exposure` and Reinhard
/// tone-mapped so HDR light (this title's key light is ~2.8x) rolls off instead of clipping.
/// `n_world` is the interpolated, world-space surface normal (already normalized). Shared by
/// the software rasterizer and mirrored exactly in the WGSL `fs_opaque` so the two agree.
pub(super) fn shade_lit(
    albedo: [f32; 3],
    n_world: [f32; 3],
    mat: &crate::capture::FragmentMaterial,
    exposure: f32,
) -> [u8; 3] {
    // Light direction is world-space "direction to the light"; N.L is clamped to the front.
    let l = {
        let d = mat.light_dir;
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if len > 1e-6 {
            [d[0] / len, d[1] / len, d[2] / len]
        } else {
            [0.0, 1.0, 0.0]
        }
    };
    let ndotl = (n_world[0] * l[0] + n_world[1] * l[1] + n_world[2] * l[2]).max(0.0);
    let mut out = [0u8; 3];
    for ch in 0..3 {
        let base = albedo[ch] / 255.0 * mat.tint[ch];
        let light = mat.ambient[ch] + mat.light_col[ch] * ndotl;
        let l = base * light * exposure;
        // Reinhard tone-map keeps the HDR bright end from hard-clipping to flat white.
        out[ch] = (l / (1.0 + l) * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Project a vertex's raw position into screen space for the given draw `space`,
/// returning `[screen_x, screen_y, depth, 1/w]`, or `None` if the vertex is behind
/// the eye (perspective `w <= 0`) and the triangle must be dropped. `width`/`height` are
/// the RASTER dimensions (already scaled by any supersample factor). `ssaa` is that factor:
/// clip-space draws (Mvp/Ndc) fill the raster via `width`/`height` and so scale for free, but
/// a Pixel-space draw carries absolute native pixel coords, so they are multiplied by `ssaa`
/// to cover the enlarged raster - exactly what the GPU's Pixel path does by mapping through the
/// native `surf_w`/`surf_h` into a full-viewport clip space.
/// Project a vertex to screen space, returning `[x, y, depth, 1/w]`.
///
/// DEPTH IS `-1/w`, NOT the clip `z/w`. GXM/PowerVR SGX resolves visibility from the clip
/// `w` (the projected view distance), not from a normalized clip `z`, and this title proves
/// it: its vertex programs emit a clip `z` that is a linear combination of the `x`, `y` and
/// `w` rows, so `z/w` is a function of the SCREEN POSITION ALONE - measured identical to
/// nine digits across the ground and every car draw covering one pixel, while `w` correctly
/// separated them (car 20.81 in front of ground 21.62). A `z/w` depth buffer therefore
/// carries no depth at all for this title and rejects geometry essentially at random.
///
/// `-1/w` is the faithful choice, not merely a workaround: it is screen-linear (so it
/// interpolates exactly across a triangle, like any projection's depth), it increases with
/// view distance so the guest's own depth func keeps its meaning ("nearer wins" for a LESS
/// test against a `+INF` clear), and for a well-formed projection - where `z/w = A + B/w` -
/// it is an increasing affine function of that `z/w`, so it produces the IDENTICAL ordering
/// a correct clip `z` would. It agrees with a conventional title and rescues this one.
/// `vp` is the guest's VIEWPORT rectangle for this draw in RASTER pixels, or `None` for "the
/// whole raster" - [`Viewport`], resolved once per draw by [`viewport_raster_rect`] through
/// `vitars_platform::gpu::viewport_rect` so this path and both GPU arms read GXM's
/// offset/half-scale convention from ONE place.
///
/// A clip-space draw (`Mvp`/`Ndc`) lands inside that rectangle instead of on the whole raster.
/// This path ignored the viewport entirely until the GXM pipeline-conformance app asked for
/// half the target and got all of it - `project` mapped an `Ndc` vertex straight onto
/// `width`/`height` and read the viewport only to INFER a target extent. A `Pixel`-space draw
/// is unaffected: it carries absolute framebuffer coordinates, which is what the viewport
/// transform produces rather than consumes.
pub(super) fn project(
    v: &Vertex,
    space: &Space,
    width: u32,
    height: u32,
    ssaa: f32,
    vp: Option<[f32; 4]>,
) -> Option<[f32; 4]> {
    let (wf, hf) = (width as f32, height as f32);
    // Where ndc (-1, +1) maps to: the viewport rectangle when the guest set one, the whole
    // raster otherwise. `(x0, y0, w, h)` with Y already DOWN, exactly as the rect that reaches
    // `set_viewport` on the GPU, so the two backends place a vertex identically.
    let [vx, vy, vw, vh] = vp.unwrap_or([0.0, 0.0, wf, hf]);
    match space {
        Space::Mvp(m) => {
            let c = transform(m, v.pos[0], v.pos[1], v.pos[2]);
            if c[3] <= 0.0 {
                return None;
            }
            let inv_w = 1.0 / c[3];
            let sx = vx + (c[0] * inv_w * 0.5 + 0.5) * vw;
            // Flip Y: NDC +Y is up, image +Y is down.
            let sy = vy + (1.0 - (c[1] * inv_w * 0.5 + 0.5)) * vh;
            Some([sx, sy, -inv_w, inv_w])
        }
        Space::Ndc => {
            let sx = vx + (v.pos[0] * 0.5 + 0.5) * vw;
            let sy = vy + (1.0 - (v.pos[1] * 0.5 + 0.5)) * vh;
            Some([sx, sy, 0.0, 1.0])
        }
        // Screen pixels already, Y down - scaled to the (possibly supersampled) raster.
        Space::Pixel => Some([v.pos[0] * ssaa, v.pos[1] * ssaa, 0.0, 1.0]),
    }
}

/// This draw's guest viewport as a rectangle of the RASTER, `[x, y, w, h]` with Y down, or
/// `None` for "the whole raster".
///
/// `vitars_platform::gpu::viewport_rect` answers in pixels of the guest's `surf_w x surf_h`
/// surface (it is the same function the GPU arms call, which is the point); `ssaa` lifts it onto
/// a supersampled raster exactly as a `Pixel`-space vertex is lifted.
///
/// GEOMETRY OUTSIDE THE VIEWPORT IS DISCARDED, not merely transformed: on the GPU the clip
/// volume maps onto the viewport rectangle, so a vertex past ndc +-1 falls outside it and the
/// rasteriser drops it. Here that is the returned rectangle being intersected into the draw's
/// scissor by the caller - without it the two backends would agree on where a draw LANDS and
/// disagree on what it OVERFLOWS onto.
pub(super) fn viewport_raster_rect(d: &Draw, surf_w: u32, surf_h: u32, ssaa: f32) -> Option<[f32; 4]> {
    // The negative control for this change - see `gpu::viewport_reaches_fixed_function`. The
    // software rasteriser is one of the two paths it switched, so it answers to the same flag.
    if !vitars_platform::gpu::viewport_reaches_fixed_function() {
        return None;
    }
    let (x, y, w, h) = vitars_platform::gpu::viewport_rect(
        d.render_state.viewport_enable,
        &d.render_state.viewport,
        surf_w,
        surf_h,
    )?;
    Some([x * ssaa, y * ssaa, w * ssaa, h * ssaa])
}

/// SceGxmPrimitiveType selectors (the high-bit-encoded enum, gxm.h): triangle list,
/// strip and fan all rasterize to triangles. Lines and points rasterize to neither, and
/// the SOFTWARE path has no representation for them - but the recompiled GPU path does
/// (`gpu::gxm_topology`), so they are carried through rather than dropped.
pub(super) const PRIM_TRIANGLES: u32 = 0x0000_0000;
pub(super) const PRIM_LINES: u32 = 0x0400_0000;
pub(super) const PRIM_POINTS: u32 = 0x0800_0000;
pub(super) const PRIM_TRIANGLE_STRIP: u32 = 0x0C00_0000;
pub(super) const PRIM_TRIANGLE_FAN: u32 = 0x1000_0000;
/// `SCE_GXM_PRIMITIVE_TRIANGLE_EDGES` - the sixth value of the enum. It rasterises the
/// EDGES of a triangle list, with `SceGxmEdgeEnableFlags` choosing which of the three
/// (0x100 / 0x200 / 0x400 for edges 01 / 12 / 20). The enum above stopped at five values,
/// so this arrived as an unnamed constant in a dropped-draw report on a phone.
///
/// # Where the flags live - MEASURED, not read from a header
/// No header we have says whether the edge flags are packed into the index words or carried
/// out of band, so the drop report printed the raw indices - and the guest's own buffer
/// answered: `[0x0, 0x1, 0x2, 0x700, 0x3, 0x4, 0x5, 0x500, 0x6, 0x7, 0x8, 0x300, ...]`.
/// Groups of FOUR words: three vertex indices, then a word carrying ONLY
/// `SceGxmEdgeEnableFlags` bits. So an edge list is expanded here into the LINE segments
/// its flags enable, and drawn as a `LineList` (`gpu::gxm_topology`). A draw whose fourth
/// words carry anything outside the three flag bits does not match that reading and is
/// still dropped - and reported with its words, exactly as the one above was.
pub(super) const PRIM_TRIANGLE_EDGES: u32 = 0x1400_0000;

/// The three `SceGxmEdgeEnableFlags` bits, as they appear in an edge list's per-triangle
/// flags word: edge 01, edge 12, edge 20.
pub(super) const EDGE_FLAG_BITS: u32 = 0x100 | 0x200 | 0x400;

/// Does this edge-list draw match the measured encoding - groups of four index words whose
/// fourth carries only `SceGxmEdgeEnableFlags` bits? A draw that does not is dropped and
/// reported rather than drawn under a reading its own buffer contradicts.
pub(super) fn edge_list_matches_packed_reading(d: &Draw) -> bool {
    let groups = d.index_count as usize / 4;
    (0..groups).all(|g| index_at(d, g * 4 + 3) as u32 & !EDGE_FLAG_BITS == 0)
}

/// How many raw index words an edge-list drop prints. Enough to see the pattern of a few
/// triangles - the whole point is to read the flag bits, not to transcribe the buffer.
pub(super) const EDGE_LIST_INDEX_DUMP: usize = 24;

/// Vertices per primitive for a topology the GPU can draw directly from the guest's own
/// index list, or `None` for one this renderer expands into triangles first.
pub(super) fn direct_topology_stride(primitive: u32) -> Option<usize> {
    match primitive {
        PRIM_LINES => Some(2),
        PRIM_POINTS => Some(1),
        _ => None,
    }
}

/// SceGxmCullMode: which screen-space winding the GPU discards. NONE draws both
/// faces; CW/CCW discard clockwise/counter-clockwise triangles respectively.
pub(super) const SCE_GXM_CULL_NONE: u32 = 0x0000_0000;
pub(super) const SCE_GXM_CULL_CW: u32 = 0x0000_0001;
pub(super) const SCE_GXM_CULL_CCW: u32 = 0x0000_0002;

/// SCE_GXM_DEPTH_WRITE_DISABLED - depth writes off (a 2D alpha overlay, not opaque 3D).
pub(super) const SCE_GXM_DEPTH_WRITE_DISABLED: u32 = 0x0010_0000;
/// `SCE_GXM_FRAGMENT_PROGRAM_DISABLED` (vitasdk `gxm.h`) - the draw rasterises into DEPTH and
/// STENCIL only and writes no colour. `SCE_GXM_FRAGMENT_PROGRAM_ENABLED` is 0, which is also
/// the context default, so a title that never calls the setter is enabled throughout.
pub(super) const SCE_GXM_FRAGMENT_PROGRAM_DISABLED: u32 = 0x0020_0000;

/// SCE_GXM_DEPTH_FUNC_LESS_EQUAL - GXM's default depth test, and what [`render_map`]
/// asks for explicitly: its depth buffer holds negated world height rather than a
/// projected z, so the draw's own recorded func does not apply.
pub(super) const SCE_GXM_DEPTH_FUNC_LESS_EQUAL: u32 = 0x00C0_0000;

/// The number of triangles a draw's topology emits from its index count.
pub(super) fn triangle_count(d: &Draw) -> usize {
    match d.primitive {
        PRIM_TRIANGLES => d.index_count as usize / 3,
        PRIM_TRIANGLE_STRIP | PRIM_TRIANGLE_FAN => (d.index_count as usize).saturating_sub(2),
        _ => 0,
    }
}

/// The three vertex indices of triangle `t`, with winding NORMALIZED so every
/// triangle presents the facing a triangle-list triangle would - a strip flips
/// winding on odd triangles, so the last two indices are swapped there to undo it.
/// Fill is winding-agnostic, but a consistent winding is what lets both the software
/// rasterizer and the GPU cull back faces uniformly (the GPU sees an expanded
/// triangle LIST, so the strip's alternation must be folded out here).
pub(super) fn tri_indices(d: &Draw, t: usize) -> [usize; 3] {
    match d.primitive {
        PRIM_TRIANGLE_STRIP => {
            let (a, b, c) = (index_at(d, t), index_at(d, t + 1), index_at(d, t + 2));
            if t & 1 == 0 { [a, b, c] } else { [a, c, b] }
        }
        PRIM_TRIANGLE_FAN => [index_at(d, 0), index_at(d, t + 1), index_at(d, t + 2)],
        _ => [
            index_at(d, t * 3),
            index_at(d, t * 3 + 1),
            index_at(d, t * 3 + 2),
        ],
    }
}

/// Whether a triangle with signed screen-space area `area` (from [`edge`], in the
/// Y-down framebuffer space [`project`] emits) is culled under `cull_mode`. The winding
/// sign is pinned EMPIRICALLY against this title's ground plane: the ground is a
/// `SCE_GXM_CULL_CCW` mesh whose camera-facing front faces must survive, and in the
/// Y-down screen space `project` emits (with strip winding normalized by `tri_indices`)
/// those front faces have POSITIVE `edge` area - so CCW-cull discards `area < 0` and
/// CW-cull discards `area > 0`. A near-zero area (an edge-on / degenerate triangle) is
/// left to the caller's separate degeneracy check.
pub(super) fn cull_backface(area: f32, cull_mode: u32) -> bool {
    match cull_mode {
        SCE_GXM_CULL_CCW => area < 0.0,
        SCE_GXM_CULL_CW => area > 0.0,
        _ => false,
    }
}

/// Read index `i` from a draw (U16 or U32 index buffer).
pub(super) fn index_at(d: &Draw, i: usize) -> usize {
    if d.index_format == 0 {
        let o = i * 2;
        if o + 2 <= d.indices.len() {
            return u16::from_le_bytes([d.indices[o], d.indices[o + 1]]) as usize;
        }
    } else {
        let o = i * 4;
        if o + 4 <= d.indices.len() {
            return u32::from_le_bytes([
                d.indices[o],
                d.indices[o + 1],
                d.indices[o + 2],
                d.indices[o + 3],
            ]) as usize;
        }
    }
    0
}

mod builder;
mod scene;
mod silent_state;
mod texture;

pub use builder::*;
pub use scene::*;
pub use texture::*;

#[cfg(test)]
mod tests;
