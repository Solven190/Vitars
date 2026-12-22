use super::*;
use crate::capture::{BoundTexture, Draw};
use std::sync::Arc;
use vitars_platform::gpu::{
    BlockFamily, BlockFormat, CompressedUpload, GuestMips, TexelSeam, Texels,
};


/// Texel block geometry for a `SceGxmTextureBaseFormat` high byte:
/// `(block_width, block_height, bytes_per_block)`. Uncompressed formats are 1x1
/// texel blocks; the BC/DXT family is 4x4 blocks of 8 bytes (BC1/BC4) or 16 bytes
/// (BC2/BC3/BC5). Shared with the host-side snapshot so both agree on the byte
/// layout; `None` for a format whose size we do not know.
/// `SCE_GXM_TEXTURE_BASE_FORMAT_YUV420P2 >> 24` - see the definition for what it is. The
/// uploader needs the same constant, so it is defined once, on the side both can reach.
pub use vitars_platform::gpu::GXM_BASE_FORMAT_YUV420P2 as YUV420P2;
pub use vitars_platform::gpu::GXM_BASE_FORMAT_YUV420P3 as YUV420P3;
pub use vitars_platform::gpu::GXM_BASE_FORMAT_YUV422 as YUV422;

/// `SCE_GXM_TEXTURE_BASE_FORMAT_P4 >> 24` - four-bit paletted, two texels per byte.
pub const P4: u32 = 0x94;
/// `SCE_GXM_TEXTURE_BASE_FORMAT_P8 >> 24` - eight-bit paletted, one index per texel.
pub const P8: u32 = 0x95;
/// `SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8 >> 24` - what a paletted texture becomes once its
/// indices have been looked up through its colour table (see `expand_paletted_texture`). A
/// palette ENTRY is a 32-bit texel in the texture's own declared swizzle, so the expansion
/// copies entries verbatim and the swizzle rides along unchanged.
pub const U8U8U8U8: u32 = 0x0c;

/// How many entries a paletted base format's colour table holds, or `None` when the format is
/// not paletted.
pub fn palette_entries(base_format: u32) -> Option<u32> {
    match base_format {
        P4 => Some(16),
        P8 => Some(256),
        _ => None,
    }
}

/// Byte offset of texel `(x, y)` within one stored LEVEL, as a `(byte, nibble)` pair - the
/// nibble is `1` for the high half of the byte and only ever non-zero for a 4-bit format.
///
/// Shared by the palette expansion's source walk and its destination walk so the two cannot
/// address a level differently. `bits` is 4, 8 or 32.
pub fn texel_element(tex_type: u32, l: &LevelLayout, bits: u32, x: u32, y: u32) -> (usize, u32) {
    if swizzled_type(tex_type) {
        // Morton order over the TEXEL grid, power-of-two padded. Every width here is a whole
        // number of texels per element or a whole number of elements per texel, so the texel
        // index is the addressing unit for all three.
        let pw = l.width.next_power_of_two();
        let ph = l.height.next_power_of_two();
        let m = morton_index(x, y, pw, ph) as usize;
        return match bits {
            4 => (m / 2, (m % 2) as u32),
            _ => (m * (bits as usize / 8), 0),
        };
    }
    let row = (y * l.stride) as usize;
    match bits {
        4 => (row + (x / 2) as usize, x % 2),
        _ => (row + (x as usize) * (bits as usize / 8), 0),
    }
}

pub fn block_layout(base_format: u32) -> Option<(u32, u32, u32)> {
    Some(match base_format {
        // 8-bit single channel (U8/S8) and 8-bit paletted (P8 - one INDEX per texel).
        0x00 | 0x01 | 0x95 => (1, 1, 1),
        // P4: four-bit paletted, so a "block" is the two texels that share one byte. The
        // capture EXPANDS both paletted formats through their colour table before anything
        // downstream sees them (`expand_paletted_texture`), so this geometry only ever has to
        // size and address the INDEX data.
        0x94 => (2, 1, 1),
        // 16-bit packed (U4U4U4U4, U1U5U5U5, U5U6U5, ...).
        0x02..=0x0b => (1, 1, 2),
        // 24-bit three-channel (U8U8U8, S8S8S8).
        0x98 | 0x99 => (1, 1, 3),
        // U2F10F10F10: a 32-bit packed HDR format, numbered up with the odd-sized formats
        // rather than with the other 32-bit ones. One retail racer renders its whole world
        // pass into a colour surface of this format, so the texture it reads that pass back
        // through is exactly this - and an unsized format is DROPPED, not approximated.
        0x9a => (1, 1, 4),
        // 32-bit (U8U8U8U8, ..., F32) and 32-bit single (U32/S32).
        0x0c..=0x1a => (1, 1, 4),
        // 64-bit four/two-channel: F16F16F16F16, U16U16U16U16, S16S16S16S16, F32F32, U32U32.
        0x1b..=0x1f => (1, 1, 8),
        // PVRTC (PVRTC1 and PVRTC2): 8-byte blocks covering 4x4 texels at 4bpp and 8x4 at
        // 2bpp. Unlike BC, a block is not decodable on its own - see `crate::pvrtc` - but its
        // GEOMETRY is what sizing and addressing need, and that is all this reports.
        0x80 | 0x82 => (8, 4, 8),
        0x81 | 0x83 => (4, 4, 8),
        // ETC1, BC1 (DXT1) and BC4 (both signs): 8-byte 4x4 blocks.
        0x84 | 0x85 | 0x88 | 0x89 => (4, 4, 8),
        // BC2 (DXT3), BC3 (DXT5), BC5 (both signs): 16-byte 4x4 blocks.
        0x86 | 0x87 | 0x8a | 0x8b => (4, 4, 16),
        // YUV420P2: two PLANES, not one surface. What is reported here is the geometry of the
        // luma plane alone - one byte per texel - because that is what stride and addressing
        // are in terms of. The second plane is accounted for in [`level_layout`], which is the
        // only place that has to know the whole thing's size.
        YUV420P2 | YUV420P3 => (1, 1, 1),
        // YUV422: packed pairs, two bytes per texel.
        YUV422 => (1, 1, 2),
        _ => return None,
    })
}

/// Round `v` up to the next multiple of `to` (a power of two).
pub(super) fn align_up_to(v: u32, to: u32) -> u32 {
    v.div_ceil(to) * to
}

/// The guest memory layout of ONE mip level of a texture: its own dimensions, the bytes
/// per block-row, and the total bytes the level occupies.
///
/// Level `l` of a `width x height` image is `max(1, width >> l) x max(1, height >> l)`, laid
/// out exactly the way level 0 is - which is why this is one function rather than the level-0
/// arithmetic written out at the snapshot site plus a second copy for the chain. A SWIZZLED
/// (Morton) level covers a power-of-two-padded BLOCK grid; a LINEAR one is row-major, with
/// uncompressed rows padded to a multiple of 8 texels (the GXM linear alignment) and
/// compressed rows block-packed.
///
/// `None` for a format [`block_layout`] cannot size.
pub fn level_layout(
    base_format: u32,
    tex_type: u32,
    width: u32,
    height: u32,
    level: u32,
) -> Option<LevelLayout> {
    let (block_w, block_h, block_bytes) = block_layout(base_format)?;
    let w = (width >> level).max(1);
    let h = (height >> level).max(1);
    if base_format == YUV420P3 {
        // Three planes: luma, then Cb and Cr each at half resolution in both axes, every
        // plane linear with the 8-texel row alignment. `stride` stays the luma stride.
        let luma_stride = align_up_to(w, 8);
        let chroma_stride = align_up_to(w.div_ceil(2), 8);
        return Some(LevelLayout {
            width: w,
            height: h,
            blocks_x: w,
            blocks_y: h,
            stride: luma_stride,
            bytes: luma_stride * h + 2 * chroma_stride * h.div_ceil(2),
        });
    }
    if base_format == YUV420P2 {
        // Two planes, each laid out linearly with GXM's 8-texel row alignment: `h` rows of
        // luma at one byte a texel, then `h/2` rows of interleaved Cb/Cr at two bytes per
        // chroma sample. `stride` stays the LUMA stride, because that is what addressing a
        // texel is in terms of; only `bytes` has to cover both planes, and it is what decides
        // how much guest memory is snapshotted - too little and the chroma half of every
        // frame is whatever was in the buffer before.
        let luma_stride = align_up_to(w, 8);
        let chroma_stride = align_up_to(w.div_ceil(2), 8) * 2;
        return Some(LevelLayout {
            width: w,
            height: h,
            blocks_x: w,
            blocks_y: h,
            stride: luma_stride,
            bytes: luma_stride * h + chroma_stride * h.div_ceil(2),
        });
    }
    let blocks_x = w.div_ceil(block_w);
    let blocks_y = h.div_ceil(block_h);
    let (stride, bytes) = if swizzled_type(tex_type) {
        let padded_x = blocks_x.next_power_of_two();
        let padded_y = blocks_y.next_power_of_two();
        (padded_x * block_bytes, padded_x * padded_y * block_bytes)
    } else {
        let row_blocks = if block_w == 1 {
            align_up_to(w, 8)
        } else {
            blocks_x
        };
        (
            row_blocks * block_bytes,
            row_blocks * block_bytes * blocks_y,
        )
    };
    Some(LevelLayout {
        width: w,
        height: h,
        blocks_x,
        blocks_y,
        stride,
        bytes,
    })
}

/// One mip level's geometry in guest memory - see [`level_layout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelLayout {
    /// The level's own texel dimensions (`max(1, base >> level)`).
    pub width: u32,
    pub height: u32,
    /// Blocks needed to COVER those dimensions. For a swizzled level the stored grid is
    /// each of these rounded up to a power of two, which is why `bytes` is not simply
    /// `blocks_x * blocks_y * block_bytes`.
    pub blocks_x: u32,
    pub blocks_y: u32,
    /// Bytes per stored block-row.
    pub stride: u32,
    /// Bytes the whole level occupies.
    pub bytes: u32,
}

/// The most mip levels a `width x height` image can have, counting level 0: the chain ends
/// at the level whose larger dimension is 1.
pub fn max_mip_levels(width: u32, height: u32) -> u32 {
    32 - width.max(height).max(1).leading_zeros()
}

/// Byte offset of level `level` from the start of ONE face, and the sum of the whole
/// `levels`-long chain when `level == levels`. Levels are stored consecutively, largest
/// first. That ordering is a claim about the DEVICE and was MEASURED, not assumed: a real mip
/// level is approximately a box filter of the one above it, and on this title's 2048x2048 atlas
/// the mean absolute difference against that reference runs 2.4-6.6 for nine levels against
/// 22-30 for an X-flipped control. See [[vitars-guest-mip-chain-layout]].
pub fn level_offset(
    base_format: u32,
    tex_type: u32,
    width: u32,
    height: u32,
    level: u32,
) -> Option<u32> {
    let mut off = 0u32;
    for l in 0..level {
        off += level_layout(base_format, tex_type, width, height, l)?.bytes;
    }
    Some(off)
}

/// Bytes from one face of a cube map to the next: the face's FULL mip chain, down to 1x1,
/// rounded up to 2 KB - whatever mip count the control word declares - except that a face whose
/// level 0 is under 2 KB is packed at its level-0 size.
///
/// MEASURED from guest memory on three titles, decoding all six faces at each candidate stride
/// (a wrong stride decodes faces 1-5 as strips of the face's own small levels or of whatever
/// follows):
/// - 128x128 UBC3, declaring ONE level: faces 22528 apart (chain 21872); three such cubes are
///   allocated back to back 0x21000 = 6 x 22528 apart. Level 0 alone (16384) is wrong.
/// - 128x128 UBC1, declaring eight: faces 12288 apart (chain 10936). 1 KB rounding (11264) is
///   wrong, and the allocation is exactly 6 x 12288.
/// - 64x64 UBC1, declaring seven: faces 4096 apart (chain 2744); 2048, 2744 and 3072 are wrong.
/// - 16x16 UBC1, declaring one: the whole cube is 768 bytes before the next texture, i.e. six
///   128-byte level-0 faces back to back - neither the chain (184) nor any rounding fits.
///
/// The size cut-off is the one fit for the last case; it is the least-measured part of the rule.
pub fn cube_face_stride(base_format: u32, tex_type: u32, width: u32, height: u32) -> Option<u32> {
    const ALIGN: u32 = 2048;
    let level0 = level_layout(base_format, tex_type, width, height, 0)?.bytes;
    if level0 < ALIGN {
        return Some(level0);
    }
    let chain = level_offset(
        base_format,
        tex_type,
        width,
        height,
        max_mip_levels(width, height),
    )?;
    Some(align_up_to(chain, ALIGN))
}

/// One mip level of `t`, as a standalone single-face [`BoundTexture`] of that level's own
/// dimensions.
///
/// Every decoder here reads `width`, `height`, `stride` and `face_bytes` off the texture and
/// nothing else, so a level presented this way decodes through EXACTLY the same code as a
/// level-0 texture of the same size - which is the point. The alternative was threading a level
/// index through `texel_rgba_face`, `decode_face_fast`, `texel_byte_offset` and the PVRTC path,
/// four places that would then each have to be right.
///
/// `None` when `t` does not hold that level, or when the format cannot be sized.
pub fn level_view(t: &BoundTexture, face: u32, level: u32) -> Option<BoundTexture> {
    let l = level_layout(t.base_format, t.tex_type, t.width, t.height, level)?;
    let off = (face * t.face_bytes
        + level_offset(t.base_format, t.tex_type, t.width, t.height, level)?)
        as usize;
    let end = off.checked_add(l.bytes as usize)?;
    if level >= t.levels || end > t.pixels.len() {
        return None;
    }
    Some(BoundTexture {
        width: l.width,
        height: l.height,
        stride: l.stride,
        faces: 1,
        face_bytes: l.bytes,
        levels: 1,
        // One level presented as its own texture declares one level, whatever the
        // chain it was cut from declared.
        declared_levels: 1,
        pixels: Arc::from(&t.pixels[off..end]),
        ..t.clone()
    })
}

/// Name a guest mip decode whose length is not the
/// level's extent, on a doubling cadence. The resize
/// that follows keeps later levels aligned either way.
fn report_guest_mip_length_mismatch(got: usize, want: usize) {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            target: "vitars::gxm",
            "guest mip length mismatch ({n} so far): decoded {got} bytes, level extent {want}; padded or truncated"
        );
    }
}

/// The guest's own levels below level 0, decoded lazily
/// layer-major, or `None` where the snapshot does not
/// hold the whole declared chain. Each level decodes
/// through [`level_view`], so it takes exactly the
/// decode a level-0 texture of that size would; the
/// presence check is layout arithmetic alone and the
/// decode runs only where an uploader reads it, on a
/// cache miss. A video frame declares one level and
/// never reaches here.
pub(super) fn guest_mips(t: &BoundTexture) -> Option<GuestMips> {
    if t.width == 0 || t.height == 0 || matches!(t.base_format, YUV420P2 | YUV420P3 | YUV422) {
        return None;
    }
    let levels = t
        .levels
        .min(t.declared_levels)
        .min(max_mip_levels(t.width, t.height));
    if levels < 2 {
        return None;
    }
    for face in 0..t.faces.max(1) {
        for level in 1..levels {
            level_view(t, face, level)?;
        }
    }
    let bpt = seam_for_format(t.base_format).bytes_per_texel();
    let bytes = (1..levels)
        .map(|level| (t.width >> level).max(1) as usize * (t.height >> level).max(1) as usize * bpt)
        .sum::<usize>()
        * t.faces.max(1) as usize;
    let src = t.clone();
    Some(GuestMips {
        levels,
        bytes,
        texels: Texels::lazy(move || {
            let seam = seam_for_format(src.base_format);
            let bpt = seam.bytes_per_texel();
            let mut out = Vec::new();
            for face in 0..src.faces.max(1) {
                for level in 1..levels {
                    let view = level_view(&src, face, level).expect("checked above");
                    let (w, h, mut bytes, _) = decode_texture_seam(&view);
                    // The uploader's length contract is the
                    // level's own extent in the seam; a
                    // decode answering another length pads
                    // or truncates rather than shifting
                    // every later level.
                    let want = (w as usize) * (h as usize) * bpt;
                    if bytes.len() != want {
                        report_guest_mip_length_mismatch(bytes.len(), want);
                    }
                    bytes.resize(want, 0);
                    out.extend_from_slice(&bytes);
                }
            }
            out
        }),
    })
}

/// The guest base formats that ARE a WebGPU block format, bit for bit.
///
/// `UBC1`/`UBC2`/`UBC3` are BC1/BC2/BC3 (DXT1/3/5) - the same 4x4 blocks with the same
/// endpoint and index encoding, which is why [`decode_bc_texel`] decodes all three with the
/// stock algorithm. BC4/BC5 (`0x88`..`0x8b`) are deliberately absent: they are one- and
/// two-channel formats whose SWIZZLE1/SWIZZLE2 routing this decoder applies itself
/// ([`bc_swizzle`]), so handing the blocks to a `Bc4`/`Bc5` view would change which
/// channel a shader reads. That is a real piece of work, not an oversight, and it is
/// worth ~0 MB on the measured frame.
pub(super) fn block_format_for(base_format: u32) -> Option<BlockFormat> {
    Some(match base_format {
        0x85 => BlockFormat::Bc1,
        0x86 => BlockFormat::Bc2,
        0x87 => BlockFormat::Bc3,
        _ => return None,
    })
}

/// Lay the guest's own compressed blocks out the way a WebGPU upload reads them, or return
/// `None` with a REPORT naming which condition stopped it.
///
/// # The four conditions, and why each one is a hard gate rather than a best effort
/// 1. **The format must be one WebGPU has** ([`block_format_for`]).
/// 2. **The channel swizzle must be the identity.** The swizzle is applied DURING the decode
///    (`swizzle4` at the end of `decode_face_fast`) and there is no shader path for it, so a
///    permuted texture handed over raw renders with its channels wrong - the failure that looks
///    like a lighting or alpha bug and is neither.
/// 3. **Both dimensions must be a multiple of the 4x4 block.** WebGPU refuses to CREATE a
///    compressed texture whose size is not, so this one fails loudly either way; gating here
///    turns a device-lost into a decode.
/// 4. **The guest must actually have a mip chain**, unless the texture is small enough to have
///    no chain at all. There is no box filter for a compressed block, so a passthrough without
///    the guest's levels ships level 0 alone, and that is the "distant road reads as white
///    speckle" failure ([[vitars-textures-need-mips]]) - trading a memory defect for an image
///    defect, which is not a trade this makes silently.
///
/// A cube map passes through face by face (see [`cube_face_stride`]); the two transcodes, which
/// build one face, refuse it.
pub(super) fn compressed_source(
    t: &BoundTexture,
    force_format: Option<BlockFormat>,
) -> Option<CompressedUpload> {
    // Nothing here is worth doing on a GPU that cannot take the result - and this runs on the
    // texture decode path of every engine, including one whose adapter exposes ASTC and ETC2
    // but not BC.
    if !vitars_platform::gpu::block_compression_available() || !compression_enabled() {
        return None;
    }
    // The lossless handover first; the lossy re-encode is the fallback, never the preference.
    // EVERY reason the passthrough declines - an unrepresentable format, a permuted channel
    // swizzle, a missing mip chain - is a reason the transcode can handle, because it decodes to
    // RGBA8 first and owns the encode from there. Routing refusals here rather than to the plain
    // decode is worth 45 MB of one measured race frame: two 4096x2048 UBC2 surfaces that declare
    // one mip level while asking the hardware to filter between levels, which the passthrough
    // must refuse and the transcode can give a full chain.
    // The passthrough is not tiered: handing over blocks the guest already built costs nothing
    // to produce, so there is no work to spread out and no reason to ship a soft version first.
    passthrough_source(t).or_else(|| transcoded_source(t, force_format))
}

/// How fast the block encoder this adapter needs actually runs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EncodeRate {
    /// BC, measured at 95 Mtexel/s. A whole 2048x2048 atlas is about 60 ms - a hitch on a first
    /// sight, once, on a machine that has the headroom.
    Fast,
    /// ETC2, measured at 12.2 Mtexel/s opaque and 4.1 with alpha on a desktop, and about
    /// 1 Mtexel/s on the mobile device this path exists for. A 2048x2048 atlas is SECONDS there.
    Slow,
}

pub(super) fn block_encode_rate() -> EncodeRate {
    match vitars_platform::gpu::block_family() {
        BlockFamily::Etc2 => EncodeRate::Slow,
        _ => EncodeRate::Fast,
    }
}

/// Texels of a single inline encode that a frame will tolerate on the SLOW encoder.
///
/// Four million covers every texture up to 1024x1024 with its chain, which is nearly all of them;
/// past that the encode is refused and the texture is decoded at full resolution instead. The
/// number bounds a HITCH, not a steady cost - it is paid once, the first time a texture is seen.
///
/// It is not a quality control and must never become one: nothing on either side of this test
/// changes what the picture looks like, only whether those bytes reach the GPU compressed or
/// expanded.
pub(super) const INLINE_ENCODE_TEXEL_LIMIT: u64 = 4 << 20;

/// HOW MUCH OF ONE FRAME THE INLINE BLOCK ENCODE MAY SPEND, in milliseconds.
///
/// `VITARS_TEX_ENCODE_BUDGET_MS` (default 2.0; `0` removes the budget and restores the
/// pre-2026-09-12 behaviour, which is the arm to A/B against).
///
/// WHY A BUDGET AND NOT A SIZE LIMIT. There is already a size limit
/// ([`INLINE_ENCODE_TEXEL_LIMIT`]), and it cannot see the defect: no SINGLE texture here is
/// oversized, but a screen transition hands the builder dozens of small ones at once and every
/// one of them is encoded in the SAME frame. MEASURED on a fighting title in the desktop
/// browser, with the build phase's new per-texture timing:
///
///   | textures built in the frame | the frame's build | per texture |
///   |---|---|---|
///   | 36 | 354.3 ms, of which 354.00 is the build | 9.8 ms |
///   | 13 | 103.2 ms, of which 102.84 | 7.9 ms |
///   | 14 |  60.6 ms, of which  60.17 | 4.3 ms |
///   | 56 |   3.2 ms, of which   3.12 | 0.06 ms |
///
/// The last row is the control: 56 textures that do NOT take this path cost nothing, so it is
/// not the count and not the cache - it is this encode, at ~150x the cost of an ordinary build,
/// and a title that hitches for a third of a second is hitching here.
///
/// A texture refused by the budget is NOT dropped and NOT approximated: it takes the ordinary
/// RGBA8 path at full resolution, which costs memory rather than picture, and the frames after
/// this one encode it when they have room. That is the same trade the size limit above already
/// makes, stated per FRAME instead of per texture
/// [[vitars-a-stall-must-not-buy-a-sentence]].
pub(super) fn inline_encode_budget_ms() -> f64 {
    static MS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        vitars_platform::knobs::var("VITARS_TEX_ENCODE_BUDGET_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(2.0)
    })
}

thread_local! {
    /// Milliseconds this frame has already spent inside the inline block encode. Reset where
    /// the decode epoch turns over, which is once per frame.
    static ENCODE_SPENT_MS: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

thread_local! {
    // (A doc comment cannot sit on a `thread_local!` invocation - rustdoc drops it and the
    // compiler warns - so what stood here is folded into the item's own doc below.)
    /// Whether the frame still has room for an inline block encode; `true` when the budget is
    /// off. Set when the last `transcoded_source` refusal was the frame BUDGET rather than a
    /// property of the texture. Only a budget refusal is worth retrying on a later frame;
    /// every other refusal is permanent and re-deciding it every frame would be pure churn.
    static ENCODE_REFUSED_FOR_BUDGET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Take the budget-refusal flag, clearing it.
pub(super) fn take_encode_refused_for_budget() -> bool {
    ENCODE_REFUSED_FOR_BUDGET.with(|c| c.replace(false))
}

pub(super) fn inline_encode_has_room() -> bool {
    let budget = inline_encode_budget_ms();
    budget <= 0.0 || ENCODE_SPENT_MS.with(|c| c.get()) < budget
}

pub(super) fn note_inline_encode(ms: f64) {
    ENCODE_SPENT_MS.with(|c| c.set(c.get() + ms));
}

/// A CPU block encode that stopped at a block boundary because the frame's budget ran out, with
/// everything needed to carry on where it left off.
///
/// # WHAT THE BUDGET ALONE COULD NOT BOUND
/// `VITARS_TEX_ENCODE_BUDGET_MS` is checked BEFORE an encode and never during it, so a frame
/// can always run ONE encode however long that one takes: the worst build frame went 226.8 ms ->
/// 45.6, and the whole of the 45.6 that was left is a single large texture. `transcoded_source`
/// has named a resumable encode as the fix for its own size refusal since that refusal was
/// written. This is it - the encode stops at a block boundary, keeps its decoded chain and the
/// blocks it has produced, and the next frame that binds the texture continues.
///
/// The unit is the BLOCK, which is what makes this free of any picture consequence: every 4x4
/// block is encoded from the source image alone ([`crate::bcenc::encode_bc1_blocks`]), so the
/// concatenation of the pieces is byte for byte the one-shot encode. Resuming cannot produce a
/// different texture; it can only produce it later.
pub(super) struct PartialEncode {
    /// The key the texture cache knows this texture by - see `tex_key`. A partial encode belongs
    /// to CONTENT, not to an address: a guest texture whose bytes change is a different key and
    /// its half-finished predecessor is worthless.
    key: u64,
    /// The format chosen on the first tier and kept, exactly as the whole-image path keeps it.
    format: BlockFormat,
    force_format: Option<BlockFormat>,
    /// The RGBA8 mip chain, decoded ONCE. The decode is not resumable and does not need to be:
    /// a texture refused by the budget takes the ordinary RGBA8 path, which decodes the same
    /// bytes anyway, so this costs nothing that the refusal avoided.
    levels: Vec<(u32, u32, Vec<u8>)>,
    /// Blocks produced so far, in chain order.
    data: Vec<u8>,
    /// Where `data` ends: the level being encoded and the block index within it.
    level: usize,
    block: u32,
    /// Frames since this was last advanced. A guest that stops binding a texture half way
    /// through its encode must not leave its decoded chain resident for the rest of the run.
    idle_frames: u32,
}

thread_local! {
    /// The ONE encode allowed to be in flight across frames.
    ///
    /// One, not a map, and the bound is the point: this holds a decoded RGBA8 mip chain, which
    /// for a 2048x2048 texture is 22 MB, and a map of them is a second unbudgeted copy of the
    /// working set in a heap that can never hand a page back. One is also all the retry
    /// mechanism can feed - `begin_frame` hands back a single deferred key per frame - so a
    /// second slot would sit empty.
    pub(super) static PARTIAL_ENCODE: std::cell::RefCell<Option<PartialEncode>> =
        const { std::cell::RefCell::new(None) };
}

/// How many frames a partial encode may go untouched before its decoded chain is released.
/// A texture the title has stopped binding is one nothing will ever come back to resume.
pub(super) const PARTIAL_ENCODE_IDLE_LIMIT: u32 = 120;

/// Blocks encoded between two clock reads. The budget can only be honoured to this granularity,
/// so it is set from the encoder's own rate: the slow (ETC2) encoder runs at about 1 Mtexel/s,
/// where 64 blocks is a millisecond, and the fast (BC) one at 95, where the same 64 blocks would
/// make the clock read the dominant cost of a large texture.
pub(super) fn encode_chunk_blocks() -> u32 {
    match block_encode_rate() {
        EncodeRate::Slow => 64,
        EncodeRate::Fast => 4096,
    }
}

/// `VITARS_TEX_ENCODE_RESUME=0` restores the OLD behaviour: an encode that starts runs to
/// completion however long it takes. An A/B ARM, so it is VALUE-sensitive rather than
/// presence-only [[vitars-knob-is-the-gate-not-the-level]].
pub(super) fn encode_resume_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::knobs::var("VITARS_TEX_ENCODE_RESUME")
            .ok()
            .as_deref()
            != Some("0")
    })
}

/// `VITARS_GXP_INDEX16=0` restores the OLD behaviour: every index widened to u32 whatever
/// the guest's buffer holds. An A/B ARM, so it is VALUE-sensitive rather than presence-only
/// [[vitars-knob-is-the-gate-not-the-level]]. See the expansion for what it costs.
pub(super) fn gxp_index16_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::var("VITARS_GXP_INDEX16").ok().as_deref() != Some("0"))
}

/// Called once per frame, where the decode epoch turns over.
pub(super) fn reset_inline_encode_budget() {
    ENCODE_SPENT_MS.with(|c| c.set(0.0));
    // AGE THE HELD ENCODE. See `PARTIAL_ENCODE_IDLE_LIMIT`: the retry mechanism drops the cache
    // entry so a later bind resumes, but nothing guarantees the title ever binds it again, and a
    // held chain that nobody resumes is exactly the leak this whole area has already paid for
    // once [[vitars-the-inline-block-encode-is-the-browser-hitch]].
    PARTIAL_ENCODE.with(|c| {
        let mut g = c.borrow_mut();
        if let Some(p) = g.as_mut() {
            p.idle_frames += 1;
            if p.idle_frames > PARTIAL_ENCODE_IDLE_LIMIT {
                *g = None;
            }
        }
    });
}

/// The lossless half of [`compressed_source`]: the guest's own blocks, or `None` with a report.
pub(super) fn passthrough_source(t: &BoundTexture) -> Option<CompressedUpload> {
    let why = |reason: &'static str| -> Option<CompressedUpload> {
        report_passthrough_refused(t.base_format, reason);
        None
    };
    // PVRTC has no WebGPU format on any adapter, so it can never pass through. Not reported as a
    // refusal - there is nothing to fix about it, and a line that fires for every PVRTC texture
    // in the title would bury the refusals that ARE actionable.
    let format = block_format_for(t.base_format)?;
    // The generated-chain arm ships no guest chain:
    // declining here lets the transcode generate one.
    if !guest_levels_rule() {
        return None;
    }
    // A PASSTHROUGH THIS ADAPTER CANNOT TAKE IS NOT A PASSTHROUGH, IT IS A DEAD END.
    //
    // The guest's `UBC1/2/3` are BC, and this returned a BC upload for them on EVERY adapter.
    // The uploader then discards it by family (`compressed_upload`) and decodes to RGBA8. That is
    // only a wasted block copy on a desktop - but `compressed_source` is `passthrough.or_else
    // (transcode)`, so returning `Some` here also meant the TRANSCODE never ran, and the whole
    // "re-encode a BC texture to ETC2 when the budget is tight" path in `transcoded_source` was
    // unreachable on exactly the device it was written for. The refusal it prints, the budget
    // pressure it consults, and the tests around it all described a branch nothing could enter.
    //
    // The family is the DEVICE's answer and the transcode's answer is the same object read the
    // other way, so asking it here costs one atomic load and makes the `or_else` mean what it
    // reads as. Not reported: an ETC2-only adapter would print this for every BC texture in the
    // title, and the transcode that follows reports what it did.
    if format.family() != vitars_platform::gpu::block_family() {
        return None;
    }
    if (t.swizzle >> 12) & 0x7 != 0 {
        return why("the channel swizzle is not the identity, and it is applied during the decode");
    }
    if !t.width.is_multiple_of(4) || !t.height.is_multiple_of(4) {
        return why("its size is not a multiple of the 4x4 block, which WebGPU requires");
    }
    // "NO CHAIN" AND "NO MIP FILTER" ARE DIFFERENT FACTS, AND ONLY ONE OF THEM BLOCKS THIS.
    //
    // A texture the guest gave one level AND told the hardware not to filter between levels is
    // one the DEVICE samples from its base level alone. Handing over that single level is then
    // the faithful answer, not a shortcut - what would be lost is a chain we invented, which the
    // Vita never had. MEASURED on a race frame: this is one 4096x2048 UBC2 surface priced at
    // 42.7 MB as RGBA8 against 8 MB of blocks, i.e. the single largest texture in the frame.
    //
    // A texture with one level and mip filtering ON is the opposite case and stays refused: the
    // hardware IS interpolating between levels, so dropping to level 0 is the "distant road
    // reads as white speckle" failure ([[vitars-textures-need-mips]]).
    let full_chain = max_mip_levels(t.width, t.height);
    // Judged on the SNAPSHOTTED levels (`t.levels`), not the declared ones: what a
    // passthrough ships is the snapshot, so a declared chain the snapshot does not hold
    // (its read came up short) is still level 0 alone on the wire.
    if t.levels < 2 && full_chain > 1 && t.mip_filter != 0 {
        return why(
            "the guest declares no mip chain for it yet asks the hardware to FILTER between \
             levels, and a compressed level 0 on its own is the white-speckle failure a \
             generated chain exists to prevent",
        );
    }
    // `stride / block_bytes` is what the LINEAR decoder uses for its row pitch, so it is what
    // this uses too - a second, independently written row walk is how two readers of the same
    // bytes come to disagree.
    let bb = format.block_bytes();
    let swizzled = swizzled_type(t.tex_type);
    // A CUBE is six faces, each its own chain `face_bytes` apart (see `cube_face_stride`), which
    // is the order the uploader hands WebGPU its layers in: every level of face 0, then face 1.
    let faces = t.faces.max(1);
    let mut data: Vec<u8> = Vec::with_capacity((t.face_bytes * faces) as usize);
    for (face, level) in (0..faces).flat_map(|f| (0..t.levels).map(move |l| (f, l))) {
        let l = level_layout(t.base_format, t.tex_type, t.width, t.height, level)?;
        let base = (face * t.face_bytes
            + level_offset(t.base_format, t.tex_type, t.width, t.height, level)?)
            as usize;
        let (pw, ph) = (
            l.blocks_x.next_power_of_two(),
            l.blocks_y.next_power_of_two(),
        );
        for by in 0..l.blocks_y {
            for bx in 0..l.blocks_x {
                // The ONLY transformation between guest memory and the GPU: a swizzled texture
                // stores its blocks in Morton order over a power-of-two-padded grid, and WebGPU
                // wants them in linear block rows. It permutes whole blocks and touches no bit
                // inside one, so it is still a passthrough - the picture the GPU decodes is the
                // picture the hardware decodes.
                let index = if swizzled {
                    morton_index(bx, by, pw, ph)
                } else {
                    by * (l.stride / bb) + bx
                };
                let off = base + (index * bb) as usize;
                match t.pixels.get(off..off + bb as usize) {
                    Some(block) => data.extend_from_slice(block),
                    // Unreachable given the snapshot sized the read from the same arithmetic -
                    // and if that ever stops being true, a short read must not become a texture
                    // of stale blocks.
                    None => return why("its snapshot is shorter than its own block layout"),
                }
            }
        }
    }
    Some(CompressedUpload {
        format,
        width: t.width,
        height: t.height,
        data: vitars_platform::gpu::CompressedData::Cpu(Arc::new(data)),
        levels: t.levels,
        transcoded: false,
    })
}

/// The guest's bytes and layout for a texture the GPU can expand itself, or `None` when this
/// format or shape is not one the shader covers.
///
/// # Which formats, and why the list is short on purpose
/// Only the 32-bit four-channel family whose entire decode is `swizzle4` over the four memory
/// bytes - `0x0c` and the three siblings that reach the same arm of
/// [`decode_uncompressed_at`]. Every other uncompressed format does arithmetic (a 10-bit lane
/// normalised, a half float widened, a signed lane biased), and porting those one at a time
/// would trade a provable equality for a set of measured ones.
///
/// `0x0c` alone is what matters: the target device's own report reads `texture decode by
/// format: 2988.8 MB total - 0x0c raw 2964.5 MB`.
///
/// # What the shader is given
/// The same addressing the CPU uses, from the same functions - `level_offset`/`level_layout`
/// and the power-of-two padding a swizzled level's Morton order runs over. A second
/// implementation of that addressing is exactly the kind of duplicate that drifts, and its
/// failure mode is a texture read plausibly out of the wrong bytes.
/// How many levels the GPU expansion builds for `t`:
/// the guest's declared chain, capped there because the
/// device never samples past it. A texture the guest
/// gave ONE level gets no chain - the device reads
/// level 0 whatever the derivatives say. The same rule
/// the CPU upload applies (`mips_for_texture` in the
/// platform's GXM caches, whose comment carries the
/// measurement); `VITARS_GXP_MIPS_GUEST_LEVELS=0` is
/// the arm back to a full generated chain for both.
pub(super) fn expanded_levels(t: &BoundTexture, w: u32, h: u32) -> u32 {
    expanded_levels_rule(t.declared_levels, w, h, guest_levels_rule())
}

/// Whether guest-authored levels are selected
/// (`VITARS_GXP_MIPS_GUEST_LEVELS=0` generates instead).
fn guest_levels_rule() -> bool {
    static GUEST_LEVELS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *GUEST_LEVELS
        .get_or_init(|| crate::knobs::var("VITARS_GXP_MIPS_GUEST_LEVELS").ok().as_deref() != Some("0"))
}

pub(super) fn expanded_levels_rule(declared: u32, w: u32, h: u32, rule: bool) -> u32 {
    if !rule {
        max_mip_levels(w, h)
    } else if declared <= 1 {
        1
    } else {
        declared.min(max_mip_levels(w, h))
    }
}

/// Chain length a transcode builds: the declared
/// count where the guest declared levels (the device
/// never samples past it), else the full chain this
/// path has always supplied a mipless texture. The
/// generated-chain arm builds the full chain whole.
fn transcoded_levels(t: &BoundTexture) -> u32 {
    transcoded_levels_rule(t.declared_levels, t.width, t.height, guest_levels_rule())
}

pub(super) fn transcoded_levels_rule(declared: u32, w: u32, h: u32, rule: bool) -> u32 {
    if rule && declared > 1 {
        declared.min(max_mip_levels(w, h))
    } else {
        max_mip_levels(w, h)
    }
}

/// Source levels the expansion decodes from the guest:
/// every snapshotted level up to the chain it builds.
/// A snapshot that came up short leaves the levels
/// below it to the box filter, as the CPU path does.
/// The generated-chain arm decodes level 0 alone.
fn guest_src_levels(t: &BoundTexture, w: u32, h: u32) -> u32 {
    guest_src_levels_rule(t.levels, expanded_levels(t, w, h), guest_levels_rule())
}

pub(super) fn guest_src_levels_rule(snapshot: u32, expanded: u32, rule: bool) -> u32 {
    if rule {
        snapshot.min(expanded).max(1)
    } else {
        1
    }
}

pub fn raw_source(t: &BoundTexture) -> Option<vitars_platform::gpu::GpuRawExpand> {
    // Byte-permutation formats only. These are the arms `decode_uncompressed_at` answers with a
    // bare `swizzle4(byte(0), byte(1), byte(2), byte(3), swizzle)` - the specials inside the
    // same numeric range (two-lane 16-bit, packed floats, depth+stencil) are matched ahead of it
    // there and must be matched ahead of it here.
    // S8S8S8S8 is not here: its lanes are signed, and a
    // raw byte expand reads them unsigned. It widens to
    // half lanes through the shared decoder instead.
    if !matches!(t.base_format, 0x0c | 0x14 | 0x16) {
        return None;
    }
    // One face only, like the transcode: the expansion builds a single layer, so a cube takes
    // the CPU decode, which walks all six.
    if t.faces != 1 {
        return None;
    }
    let (w, h) = (t.width.max(1), t.height.max(1));
    let swizzled = swizzled_type(t.tex_type);
    let mut src_levels = Vec::new();
    // The guest's own levels, decoded by the shader
    // level for level; only a level the snapshot does
    // not hold is box-filtered from the one above.
    for level in 0..guest_src_levels(t, w, h) {
        let l = level_layout(t.base_format, t.tex_type, w, h, level)?;
        let off = level_offset(t.base_format, t.tex_type, w, h, level)?;
        // A level the guest's allocation does not actually reach is not a level - the CPU path
        // discovers this through `level_view` returning `None` and box-filters from the level
        // above instead, and stopping here is the same rule.
        if (off as usize).saturating_add(l.bytes as usize) > t.pixels.len() {
            break;
        }
        src_levels.push(vitars_platform::gpu::SrcLevel {
            byte_offset: off,
            width: l.width,
            height: l.height,
            // For an uncompressed level the "block" is one texel, so this carries the ROW
            // STRIDE IN TEXELS, which is what a LINEAR level addresses through.
            blocks_x: if level == 0 {
                t.stride / 4
            } else {
                l.stride / 4
            },
            blocks_y: l.height,
            padded_x: if swizzled {
                l.width.next_power_of_two()
            } else {
                l.width
            },
            padded_y: if swizzled {
                l.height.next_power_of_two()
            } else {
                l.height
            },
            swizzled,
        });
    }
    if src_levels.is_empty() {
        return None;
    }
    Some(vitars_platform::gpu::GpuRawExpand {
        src: t.pixels.clone(),
        width: w,
        height: h,
        levels: expanded_levels(t, w, h),
        swizzle: (t.swizzle >> 12) & 0x7,
        src_levels,
        codec: None,
    })
}

/// The same plan for a texture the guest gave us as BC BLOCKS, so the expansion to RGBA8 runs
/// on the GPU instead of the CPU. `None` when this texture is not one of them.
///
/// # Why this exists beside the transcode, and why it is not the transcode
/// A GPU with no BC support cannot take the guest's blocks verbatim, and `transcoded_source`
/// deliberately declines to re-encode a BC texture that already fits the budget: ETC2 is a
/// second LOSSY step over the guest's own compression and buys only megabytes. So such a
/// texture fell through to the CPU decode - and on the device that is the largest thing left.
/// MEASURED there: one frame's texture working set is 130 MB with `0x85 BC -> RGBA8 x136
/// (98.1 MB)`, and the run's slowest frames are ~600 ms at ORDINARY host-call counts, which
/// makes them ours rather than the guest's.
///
/// This changes where that decode runs, not what it produces. Same RGBA8, same generated mip
/// chain, same memory - so it trades no image quality, which is the whole reason it can be
/// unconditional where the ETC2 re-encode cannot be.
/// [[vitars-never-trade-quality]] [[vitars-phone-gpu-has-no-bc]]
pub fn block_source(t: &BoundTexture) -> Option<vitars_platform::gpu::GpuRawExpand> {
    use vitars_platform::gpu::SourceCodec;
    if !matches!(t.base_format, 0x85..=0x87) {
        return None;
    }
    // The GPU transcoder builds one layer; a cube takes the CPU decode, which walks all six.
    if t.faces != 1 {
        return None;
    }
    // NO CHANNEL SWIZZLE. `decode_bc` spends `src_format` on the BASE FORMAT, so it has
    // nowhere to carry a SWIZZLE4 selector and does not apply one; the CPU decoder does. A
    // swizzled texture must therefore keep the CPU path or it renders with its channels in the
    // wrong order. `gpu_transcode` refuses it for exactly this reason.
    if (t.swizzle >> 12) & 0x7 != 0 {
        return None;
    }
    let (w, h) = (t.width.max(1), t.height.max(1));
    let swizzled = swizzled_type(t.tex_type);
    let mut src_levels = Vec::new();
    // The guest's own levels, as in `raw_source`.
    for level in 0..guest_src_levels(t, w, h) {
        let l = level_layout(t.base_format, t.tex_type, w, h, level)?;
        let off = level_offset(t.base_format, t.tex_type, w, h, level)?;
        if (off as usize).saturating_add(l.bytes as usize) > t.pixels.len() {
            break;
        }
        src_levels.push(vitars_platform::gpu::SrcLevel {
            byte_offset: off,
            width: l.width,
            height: l.height,
            blocks_x: l.blocks_x,
            blocks_y: l.blocks_y,
            // A swizzled block image is Morton-addressed over BLOCKS, so the padding is the
            // block count rounded up - not the texel count. Same as `gpu_transcode`.
            padded_x: if swizzled {
                l.blocks_x.next_power_of_two()
            } else {
                l.blocks_x
            },
            padded_y: if swizzled {
                l.blocks_y.next_power_of_two()
            } else {
                l.blocks_y
            },
            swizzled,
        });
    }
    if src_levels.is_empty() {
        return None;
    }
    Some(vitars_platform::gpu::GpuRawExpand {
        src: t.pixels.clone(),
        width: w,
        height: h,
        levels: expanded_levels(t, w, h),
        // Unused by the block decoder - see the refusal above.
        swizzle: 0,
        src_levels,
        codec: Some(SourceCodec::Bc {
            base_format: t.base_format,
        }),
    })
}

/// Whether compressed textures reach the GPU compressed at all. ON, and the only reason to set
/// `VITARS_TEX_COMPRESS=0` is to A/B against the plain decode.
///
/// # ONE knob, and it only turns the feature OFF
/// This was three: a passthrough switch, a transcode switch defaulting to OFF, and a mip probe.
/// That is three forks the default path never takes, and the transcode one was worse than
/// surface area - it put the large half of the win (232 MB -> 57 MB, at a measured mean error of
/// 1.78/255) behind a flag that the engine the work exists for would never have set. A knob is
/// not a way to defer a decision: if the measurement says it is better, it is the default.
///
/// Cached, like every knob on this path: this is tested once per distinct texture, and reading
/// an unset environment variable on Windows copies and re-encodes the whole environment block.
pub(super) fn compression_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::knobs::var("VITARS_TEX_COMPRESS").ok().as_deref() != Some("0"))
}

/// Re-encode a texture WebGPU has no format for (PVRTC), or one the passthrough refused, so it
/// can live on the GPU compressed instead of landing there as RGBA8 at eight times its size.
///
/// # The trade, stated plainly, and why it is the DEFAULT
/// PVRTC is 172.4 MB of a measured 274 MB race frame - the largest item by far, and the reason a
/// phone's allocation fails and the draw comes out WHITE. It is also the one family that CANNOT
/// pass through: no WebGPU adapter exposes a PVRTC format, so the choice is RGBA8 or a
/// re-encode, and a re-encode means PVRTC -> RGBA8 -> BC, two lossy block codecs in series.
///
/// MEASURED against the plain decode on that frame: the working set goes **232 MB -> 57 MB**,
/// the wall clock does not move (62.2 s against 63.9 s - the encode is one-off per texture and
/// pays for itself in evictions not taken), and the picture costs **mean 1.78 of 255,
/// PSNR 38.2 dB, 99.7% of channels within 16 levels** - indistinguishable side by side at
/// 960x544. An 8x memory cut for an error smaller than the dithering already in the source is
/// not a decision worth deferring to a flag nobody sets.
///
/// It is not "unfaithful" in any direction that was available: the Vita samples PVRTC directly
/// and we cannot, so the real choice is between a picture that is slightly re-quantised and one
/// that does not fit in memory.
///
/// # It supplies a full chain whichever way the guest stored the texture
/// Unlike the passthrough, this path OWNS the encode, so a texture the guest left mipless can
/// still be given a box-filtered chain - built in RGBA8, where a box filter is meaningful, and
/// encoded level by level. That removes the one condition that refuses a passthrough outright.
pub(super) fn transcoded_source(
    t: &BoundTexture,
    force_format: Option<BlockFormat>,
) -> Option<CompressedUpload> {
    // Only formats that are ALREADY block-compressed on the guest. Re-encoding an uncompressed
    // texture would be a pure quality loss to save memory the title never asked to spend, and
    // the uncompressed formats are 0.8 MB of a 274 MB frame - there is nothing there to win.
    if crate::pvrtc::Variant::from_base_format(t.base_format).is_none()
        && block_format_for(t.base_format).is_none()
    {
        return None;
    }
    let why = |reason: &'static str| -> Option<CompressedUpload> {
        report_passthrough_refused(t.base_format, reason);
        None
    };
    if t.faces != 1 {
        return why("it is a cube map, and the block transcode encodes one face");
    }
    if !t.width.is_multiple_of(4) || !t.height.is_multiple_of(4) {
        return why("its size is not a multiple of the 4x4 block, which WebGPU requires");
    }
    // THE GPU BUILDS THE BLOCKS WHEN IT CAN, AND THEN NOTHING BELOW THIS RUNS.
    //
    // Everything after this point - the per-level decode, the box filter, the block encode - is
    // the work that MEASURED at `BUILD 21,182 ms` on one transition frame of the target device,
    // while its GPU sat at `pass 3.3 ms`. `gpu_transcode` produces the same chain from the same
    // bytes in compute shaders and hands back a plan instead of megabytes, so a texture that
    // takes this path costs one buffer write of the guest's own compressed bytes and nothing
    // else on the CPU.
    //
    // IT IS ASKED FIRST, AND THAT MOVES BOTH REFUSALS BELOW OUT OF ITS WAY.
    //
    // Both of them are statements about the CPU ENCODER - one says a BC texture is not worth
    // re-encoding because the CPU cost outweighs the megabytes, the other says a large texture
    // cannot be encoded inside a frame at all. Neither is true of a compute shader, and leaving
    // them in front of this would have kept the two most expensive cases in the title - the big
    // atlases, and every BC texture on an adapter that cannot take BC - on the CPU path they
    // exist to describe. They still guard the CPU fallback, which is exactly what they are about.
    // EXCEPT A BC TEXTURE THAT FITS THE BUDGET, WHICH IS NOT RE-ENCODED ON THE GPU EITHER.
    //
    // The BC refusal further down was moved out of this path on the reading that it was only
    // about CPU cost. It was also about QUALITY - ETC2 is a second lossy step over the guest's
    // own compression and buys only megabytes (see `block_source`, which decodes such a texture
    // on the GPU exactly and was written on the understanding that this refusal still applied)
    // - and the GPU encode is not free either. MEASURED on the phone (a fighting title's round start): 1.3 s of
    // GPU time in one frame re-encoding the new fight's textures, 36 of them BC3, freezing the
    // display 1.6 s and then 0.6 s more while the queue caught up; with compression off the
    // same frame took 4 ms of GPU. So BC waits for real budget pressure here too, exactly as the
    // CPU path always has. PVRTC is untouched: its exemption is a measured MEMORY decision.
    if force_format.is_none()
        && block_format_for(t.base_format).is_some()
        && !vitars_platform::gpu::texture_budget_pressure()
    {
        return why(
            "it is a BC format that already fits the texture budget as RGBA8: `block_source` \
             decodes it on the GPU exactly, and re-encoding it to ETC2 is a second lossy step \
             that cost the phone's GPU over a second at one screen transition. It will be \
             re-encoded if the budget tightens",
        );
    }
    if let Some(plan) = gpu_transcode(t, force_format) {
        return Some(plan);
    }

    // NO COMPRESSED FORMAT IS RE-ENCODED UNLESS THE BUDGET IS ACTUALLY TIGHT, AND THAT
    // NOW INCLUDES PVRTC.
    //
    // `UBC1/2/3` ARE BC1/2/3: they pass through untouched on any desktop, and on an ETC2-only
    // adapter re-encoding them ON THE CPU is the most expensive path there is (decode the blocks
    // to RGBA8, then encode ETC2 *with* an EAC alpha block).
    //
    // MEASURED on the device once the PVRTC half landed: the race frame's working set fell to
    // **82 MB against a 256 MB budget**, of which 82 MB WAS those BC textures sitting as RGBA8.
    // They already fit. Spending the scarcest resource on this machine to shrink something that
    // fits is the trade backwards, so it is made only while the budget is actually tight.
    //
    // PVRTC IS EXEMPT FROM THAT TEST, AND EXTENDING THE TEST TO IT WAS TRIED AND MEASURED
    // AND IS WRONG. DO NOT RE-PROPOSE IT.
    //
    // The argument for extending it looks airtight on paper, which is why it is written out
    // here rather than left to be re-derived. It runs: PVRTC's exemption rests on "its only
    // alternative is an eight-fold expansion", but BC1 expands by the same 8x; both fallbacks
    // are lossless with respect to the guest's asset; and the re-encode is a SECOND lossy step
    // on an already-lossy one, which the GPU-encoder gate 150 lines below refuses in as many
    // words ("a cheap encoder is a reason to spend CPU, never a reason to spend QUALITY").
    // Every one of those statements is true.
    //
    // **MEASURED 2026-08-28b on a racer's campaign race, and the trade is not close:
    // one frame's texture working set went 62 MB -> 207 MB, 3.3x.** The picture did improve -
    // 48% of pixels at max delta 15 across the whole front end, which is exactly the BC1
    // re-encode error disappearing - but a delta of 15 is not worth 145 MB on a device where
    // going over the budget is not a slow frame, it is unbounded GPU memory and a worker the
    // browser kills with no error, no crash event and no log line (see
    // `report_texture_budget_exceeded`).
    //
    // **The asymmetry the original wording asserted loosely is real and QUANTITATIVE**: titles
    // use PVRTC for nearly everything (this race binds 99 PVRTC textures against 8 BC ones), so
    // "the same 8x" applies to a completely different share of the working set. That is what
    // makes the BC case affordable and this one not.
    if block_format_for(t.base_format).is_some()
        && !vitars_platform::gpu::texture_budget_pressure()
    {
        return why(
            "it is a BC format that already fits the texture budget as RGBA8, and re-encoding it \
             to ETC2 costs a block decode plus an alpha-carrying encode - CPU this device needs \
             more than it needs the megabytes. It will be re-encoded if the budget tightens",
        );
    }
    // AN ENCODE TOO BIG FOR A FRAME IS NO LONGER REFUSED - IT IS RESUMED.
    //
    // A screen transition binds a hundred textures at once and this encoder runs at about
    // 1 Mtexel/s on the device it exists for, so a 2048x2048 atlas encoded inline is seconds of
    // frozen guest. Two answers were tried before this one and both are recorded here so neither
    // comes back. A REDUCED-resolution version grown later is a quality trade and does not
    // belong here: on the device it never got past 128 texels a side, an atlas at a sixteenth of
    // its resolution per axis. A flat size REFUSAL is honest but permanent - the texture spends
    // the whole run as RGBA8, at eight times its size, on the engine that can least afford it.
    //
    // The BLOCK is what makes the third answer possible. Every 4x4 block is encoded from the
    // source image alone, so an encode can stop on any block boundary and continue next frame,
    // at the guest's own resolution, producing byte for byte what the one-shot encode produced.
    // See `PartialEncode`. The picture is still not the variable; only WHEN it arrives is.
    //
    // The SIZE limit therefore survives only as the old arm: with resumption off
    // (`VITARS_TEX_ENCODE_RESUME=0`) a big encode has nothing to bound it and the refusal is
    // still the honest behaviour.
    let full_texels = (t.width as u64 * t.height as u64 * 4) / 3;
    if !encode_resume_enabled()
        && full_texels > INLINE_ENCODE_TEXEL_LIMIT
        && block_encode_rate() == EncodeRate::Slow
    {
        return why(
            "encoding it at the guest's own resolution would stall the frame on this device's \
             CPU encoder, and a smaller version is not an option - the picture is not something \
             to trade. It takes the ordinary decode path at full resolution and costs memory \
             instead. Resumption is OFF (VITARS_TEX_ENCODE_RESUME=0), which is what would \
             otherwise remove this refusal",
        );
    }

    // The encode already under way for THIS texture, if the budget stopped one. Taken out of the
    // slot while it is worked on, and put back only if it is still unfinished at the end.
    let key = tex_key(t);
    let mut held = PARTIAL_ENCODE.with(|c| {
        let mut g = c.borrow_mut();
        match g.as_ref() {
            // A held encode for a DIFFERENT texture, or for a different forced format, is not
            // this call's business and is left where it is.
            Some(p) if p.key == key && p.force_format == force_format => g.take(),
            _ => None,
        }
    });

    // AND ONLY WHILE THE FRAME STILL HAS ROOM FOR ONE. See `inline_encode_budget_ms`: the
    // size limit above asks whether ONE texture is too big, and a screen transition's defect is
    // that THIRTY-SIX small ones are encoded in the same frame.
    //
    // A held encode is put BACK before refusing: the budget refuses the FRAME, not the texture,
    // and throwing away the blocks already produced would turn a defer into a restart.
    if !inline_encode_has_room() {
        if let Some(p) = held {
            PARTIAL_ENCODE.with(|c| *c.borrow_mut() = Some(p));
        }
        ENCODE_REFUSED_FOR_BUDGET.with(|c| c.set(true));
        return why(
            "this frame has already spent its inline block-encode budget, and a transition that \
             hands the builder dozens of new textures at once would otherwise encode every one \
             of them before the frame could be presented - MEASURED at 354 ms for 36 textures. \
             It takes the ordinary decode path at full resolution and costs memory instead; a \
             later frame encodes it. Raise or remove the budget with \
             VITARS_TEX_ENCODE_BUDGET_MS",
        );
    }
    let t_encode = build_now();
    if held.is_none() {
        // Every level as RGBA8: the guest's own where it has them, box-filtered from the level
        // above where it does not. Mixing the two would be worse than either - the chain has to
        // be consistent, so the guest's levels are used for as long as they last.
        //
        // NOT resumable, and it does not need to be: a texture whose encode is deferred takes the
        // ordinary RGBA8 path, which decodes exactly these bytes anyway, so the decode is work
        // the frame was going to do either way. Only the ENCODE was ever the 354 ms.
        let want = transcoded_levels(t);
        let src_levels = guest_src_levels(t, t.width, t.height);
        let mut levels: Vec<(u32, u32, Vec<u8>)> = Vec::new();
        for level in 0..want {
            if level < src_levels
                && let Some(view) = level_view(t, 0, level)
            {
                let (w, h, rgba, seam) = decode_texture_seam(&view);
                if seam != TexelSeam::Rgba8 {
                    return why("it decodes onto the half seam, which is DATA and not colour");
                }
                levels.push((w, h, rgba));
                continue;
            }
            let Some((pw, ph, prev)) = levels.last() else {
                return why("its level 0 could not be decoded");
            };
            let (w, h, rgba) = halve_rgba8(*pw, *ph, prev);
            levels.push((w, h, rgba));
        }
        // ONE format for the whole texture: a mip chain is a single GPU texture, so a level that
        // happens to be opaque cannot be BC1 while its neighbour is BC3. Any alpha anywhere means
        // the alpha-carrying format for all of it.
        //
        // AND ONE FORMAT FOR THE WHOLE TEXTURE'S LIFE, ACROSS TIERS.
        //
        // The opacity test can only see the levels THIS tier decoded, and a preview tier decodes
        // only the small ones. A texture whose small levels happen to be opaque while its level 0
        // is not would be encoded without alpha at preview and with it after promotion - so an
        // alpha-tested surface would render as a solid block for the second or so before it was
        // promoted, and then quietly fix itself. That is a defect that only appears during a
        // transition and repairs itself before anyone can look at it. The first tier's decision
        // is carried instead, so a promotion changes resolution and nothing else.
        //
        // A RESUMED encode reads it out of `PartialEncode` rather than re-deriving it, for the
        // same reason: the chain cannot change format half way down.
        let format = match force_format {
            Some(f) => f,
            None => {
                let opaque = levels.iter().all(|(_, _, px)| crate::bcenc::is_opaque(px));
                // Encode for the family the ADAPTER takes. A desktop takes BC; the phone this
                // work exists for takes ETC2 and nothing else, and encoding BC for it produced a
                // 354 MB working set while the report claimed a win.
                match (vitars_platform::gpu::block_family(), opaque) {
                    (BlockFamily::Etc2, true) => BlockFormat::Etc2Rgb8,
                    (BlockFamily::Etc2, false) => BlockFormat::Etc2Rgba8,
                    (_, true) => BlockFormat::Bc1,
                    (_, false) => BlockFormat::Bc3,
                }
            }
        };
        held = Some(PartialEncode {
            key,
            format,
            force_format,
            levels,
            data: Vec::new(),
            level: 0,
            block: 0,
            idle_frames: 0,
        });
    }
    let mut st = held.expect("built above when there was nothing held");
    st.idle_frames = 0;
    // THE BUDGET IS NOW CHECKED DURING THE ENCODE, WHICH IS THE WHOLE CHANGE.
    //
    // It was checked only BEFORE one, so a frame could always run a single encode however long
    // that one took - and that single encode is exactly what survived in the 45.6 ms the budget
    // brought the worst build frame down to.
    let budget = inline_encode_budget_ms();
    let chunk = encode_chunk_blocks();
    let resume = encode_resume_enabled();
    while st.level < st.levels.len() {
        let (w, h, rgba) = &st.levels[st.level];
        let total = crate::bcenc::block_count(*w, *h);
        let n = chunk.min(total - st.block);
        let piece = match st.format {
            BlockFormat::Bc1 => crate::bcenc::encode_bc1_blocks(*w, *h, rgba, st.block, n),
            BlockFormat::Bc3 => crate::bcenc::encode_bc3_blocks(*w, *h, rgba, st.block, n),
            BlockFormat::Etc2Rgb8 => {
                crate::etcenc::encode_etc2_rgb8_blocks(*w, *h, rgba, st.block, n)
            }
            BlockFormat::Etc2Rgba8 => {
                crate::etcenc::encode_etc2_rgba8_blocks(*w, *h, rgba, st.block, n)
            }
            // BC2 is never CHOSEN as a transcode target - its 4-bit uncompressed alpha is
            // strictly worse than BC3's interpolated block at the same size.
            BlockFormat::Bc2 => unreachable!("BC2 is a passthrough format, never a transcode one"),
        };
        st.data.extend_from_slice(&piece);
        st.block += n;
        if st.block >= total {
            st.level += 1;
            st.block = 0;
        }
        // `budget <= 0` is the budget OFF, and with resumption off there is nothing to stop for:
        // both of those arms run the whole chain here, which is what makes them the same encode
        // as before this existed.
        if resume
            && budget > 0.0
            && ENCODE_SPENT_MS.with(|c| c.get()) + (build_now() - t_encode) >= budget
        {
            break;
        }
    }
    // Charged whether it finished or not - the frame spent it either way, and a partial encode
    // that did not charge its time would let the next texture spend the same budget again.
    note_inline_encode(build_now() - t_encode);
    if st.level < st.levels.len() {
        // UNFINISHED. Held for the next frame, and reported as a BUDGET refusal so `texture()`
        // pushes the key onto `encode_deferred` - which is what drops the cache entry so a later
        // bind comes back here instead of hitting a cached RGBA8 texture for ever. A deferral
        // with no retry is a LEAK, not a defer, and this area has paid for that once already.
        PARTIAL_ENCODE.with(|c| *c.borrow_mut() = Some(st));
        ENCODE_REFUSED_FOR_BUDGET.with(|c| c.set(true));
        return why(
            "its block encode ran past this frame's budget and was SUSPENDED on a block \
             boundary; the blocks already produced are kept and a later frame continues it. \
             Until it finishes the texture takes the ordinary RGBA8 path at full resolution, \
             exactly as a refused one does - a half-encoded texture is never bound. Raise or \
             remove the budget with VITARS_TEX_ENCODE_BUDGET_MS",
        );
    }
    let (tw, th) = (st.levels[0].0, st.levels[0].1);
    let format = st.format;
    let levels = st.levels.len() as u32;
    report_transcoded(t.base_format, format);
    Some(CompressedUpload {
        format,
        width: tw,
        height: th,
        data: vitars_platform::gpu::CompressedData::Cpu(Arc::new(st.data)),
        levels,
        transcoded: true,
    })
}

/// Describe a texture the GPU can transcode by itself, or `None` if this one has to go through
/// the CPU.
///
/// # What this function is careful NOT to do
/// It reads no texels. Every decision here comes from the guest's format, its layout arithmetic,
/// and - for the one question that genuinely needs the content - the source blocks' own opacity
/// FLAGS, which are one word per eight bytes rather than a decode. That matters because the whole
/// value of the GPU path is that the CPU never touches the image, and a "cheap" CPU pass to decide
/// something about it would put most of the cost straight back.
///
/// # Why only PVRTC, and only to ETC2
/// PVRTC is the family that cannot pass through on any adapter and is 172 MB of one measured race
/// frame, so it is the whole problem. ETC2 is the family the target device takes, and it is the
/// only one whose encoder was ever the bottleneck - BC runs at 95 Mtexel/s, and it is also what
/// produces the blocks in the desktop's headless render, which is the determinism oracle every
/// capture in this project is compared against. Moving that encoder would retire the comparison
/// to fix a cost that does not exist on that engine.
pub(super) fn gpu_transcode(t: &BoundTexture, force_format: Option<BlockFormat>) -> Option<CompressedUpload> {
    use vitars_platform::gpu::{CompressedData, GpuTranscode, SourceCodec, SrcLevel};

    if vitars_platform::gpu::block_family() != BlockFamily::Etc2 {
        return None;
    }
    // The channel swizzle is applied during the CPU decode and the shaders do not implement it,
    // exactly as `texel_rgba_face` does not apply it to PVRTC. Identity only.
    if (t.swizzle >> 12) & 0x7 != 0 {
        return None;
    }
    // ALPHA IS DECIDED FROM THE SOURCE BLOCKS' OWN FLAGS, NOT FROM DECODED TEXELS.
    //
    // Both source families state their alpha structurally. A PVRTC block declares whether each of
    // its two colours is opaque, and 4bpp punch-through is a property of its modulation mode - so
    // an image whose every block is opaque and punch-through-free decodes to alpha 255 everywhere,
    // whatever the interpolation does, because the interpolation is between two 255s. BC1 is
    // opaque unless a block takes its 3-colour punch-through mode, which is a comparison of the
    // two stored endpoints; BC2 and BC3 carry a real alpha channel and are never assumed opaque.
    //
    // Either way the question is answered by reading a word or two per block instead of expanding
    // the image - which matters, because the entire value of this path is that the CPU never
    // touches the texels.
    let face = &t.pixels[..t.face_bytes.min(t.pixels.len() as u32) as usize];
    let (codec, opaque) = match crate::pvrtc::Variant::from_base_format(t.base_format) {
        Some(v) => (
            SourceCodec::Pvrtc {
                two: v.two,
                four_bpp: v.four_bpp,
            },
            crate::pvrtc::face_is_opaque(face, v),
        ),
        None => match t.base_format {
            0x85..=0x87 => {
                // A BC SOURCE IS RE-ENCODED ONLY WHILE THE BUDGET IS TIGHT, exactly as the
                // CPU path decides it - and for a reason the CPU path's own cost argument
                // happens to share but does not state: **decoding BC to RGBA8 is EXACT**. Those
                // are the texels the hardware samples, so RGBA8 is the faithful upload and an
                // ETC2 re-encode is a SECOND lossy step on top of the guest's own compression.
                //
                // PVRTC above is not subject to this: no adapter has a PVRTC format at all, so
                // its only alternative is an eight-fold expansion, and transcoding it is the
                // whole reason this path exists. BC is the opposite case - it passes through
                // untouched on any desktop and, where it cannot, it still DECODES exactly.
                //
                // This gate was missing here while the CPU path had it, so the cheap GPU encoder
                // took the trade unconditionally. MEASURED on the user's device: format 0x87
                // re-encoded to `Etc2Rgba8` on a frame whose whole texture working set was
                // **1 MB against a 256 MB budget** - paying picture quality to shrink something
                // that fit many times over. A cheap encoder is a reason to spend CPU, never a
                // reason to spend QUALITY. [[vitars-never-trade-quality]]
                if !vitars_platform::gpu::texture_budget_pressure() {
                    return None;
                }
                (
                    SourceCodec::Bc {
                        base_format: t.base_format,
                    },
                    t.base_format == 0x85 && bc1_face_is_opaque(face),
                )
            }
            _ => return None,
        },
    };
    let format = force_format.unwrap_or(if opaque {
        BlockFormat::Etc2Rgb8
    } else {
        BlockFormat::Etc2Rgba8
    });
    if format.family() != BlockFamily::Etc2 {
        return None;
    }

    // The guest's own levels, addressed by the same `level_layout` the CPU path uses. A second
    // implementation of this addressing in WGSL is exactly the kind of duplicate that drifts, and
    // its failure mode is a texture decoded plausibly out of the wrong bytes.
    let swizzled = swizzled_type(t.tex_type);
    let mut src_levels = Vec::new();
    for level in 0..guest_src_levels(t, t.width, t.height) {
        let l = level_layout(t.base_format, t.tex_type, t.width, t.height, level)?;
        let off = level_offset(t.base_format, t.tex_type, t.width, t.height, level)?;
        // A level the guest's allocation does not actually reach is not a level. The CPU path
        // discovers this through `level_view` returning `None` and falls back to box-filtering
        // from the level above; the same rule applies here, and stopping is how it is expressed.
        if (off as usize).saturating_add(l.bytes as usize) > t.pixels.len() {
            break;
        }
        src_levels.push(SrcLevel {
            byte_offset: off,
            width: l.width,
            height: l.height,
            blocks_x: l.blocks_x,
            blocks_y: l.blocks_y,
            padded_x: if swizzled {
                l.blocks_x.next_power_of_two()
            } else {
                l.blocks_x
            },
            padded_y: if swizzled {
                l.blocks_y.next_power_of_two()
            } else {
                l.blocks_y
            },
            swizzled,
        });
    }
    if src_levels.is_empty() {
        return None;
    }
    let levels = transcoded_levels(t);
    report_transcoded(t.base_format, format);
    Some(CompressedUpload {
        format,
        width: t.width,
        height: t.height,
        levels,
        transcoded: true,
        data: CompressedData::Gpu(GpuTranscode {
            src: t.pixels.clone(),
            codec,
            width: t.width,
            height: t.height,
            levels,
            src_levels,
        }),
    })
}

/// Whether a BC1 face decodes to alpha 255 everywhere, WITHOUT decoding it.
///
/// BC1 is opaque except in its 3-colour mode, which a block selects by storing `c0 <= c1`, and
/// even then only the texels whose index is 3 are transparent. So a face where every block has
/// `c0 > c1` is opaque, full stop - two 16-bit reads per block against a whole-image decode.
///
/// Conservative in the safe direction: a 3-colour block none of whose texels actually take index
/// 3 reads as translucent here, which costs the 8 bpp target instead of 4 bpp. Memory, never a
/// wrong picture. Checking the indices too would be exact and would read the whole block; the
/// mode word is the cheap 90%, and BC1 is the format least likely to carry alpha in the first
/// place.
pub(super) fn bc1_face_is_opaque(bytes: &[u8]) -> bool {
    for block in bytes.chunks_exact(8) {
        let c0 = u16::from_le_bytes([block[0], block[1]]);
        let c1 = u16::from_le_bytes([block[2], block[3]]);
        if c0 <= c1 {
            return false;
        }
    }
    true
}

/// Report - once per (guest format, chosen block format) - that a texture was RE-ENCODED.
///
/// A transcode is not a passthrough and must never read like one in a log: the blocks the GPU
/// gets are ours, not the guest's, and the picture is a second lossy step away from the asset.
/// Whoever reads a capture and sees the working set collapse is entitled to know which of the
/// two things did it.
pub(super) fn report_transcoded(base_format: u32, to: BlockFormat) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<(u32, u32)>>> = Mutex::new(None);
    let key = (base_format, to as u32);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert(key) {
        return;
    }
    // "HAS NO WebGPU FORMAT" WAS WRONG FOR HALF THE FORMATS THAT REACH HERE.
    //
    // It is true of PVRTC, which no adapter can take. It is FALSE of `UBC1/2/3`, which are BC1/2/3
    // and pass through untouched on any desktop - they reach this path only because THIS adapter
    // has no BC. The old wording told a reader that a BC texture was unrepresentable in WebGPU,
    // which sends the next investigation looking for a missing format rather than at the adapter.
    // THE TWO BRANCHES ARE NOT THE SAME KIND OF FACT, and only one is owed a fix.
    //
    // PVRTC: no WebGPU adapter has the format, on any platform, and none is going to. There is
    // no version of this engine that stops transcoding a PVRTC texture, so reporting it as a
    // warning is telling a player, every run, what the emulator IS. That is STATUS - still
    // recorded, still in every diagnostics report, still the answer to "why did the texture
    // working set grow 8x" - but not a claim that something is broken.
    //
    // The other branch IS a warning: a UBC texture is BC and passes through untouched on any
    // desktop adapter. Reaching here means THIS adapter refused a family it could have taken,
    // which is a property of the machine and can change - and the picture pays for it.
    if crate::pvrtc::Variant::from_base_format(base_format).is_some() {
        tracing::info!(
            target: "vitars::status",
            "gxm textures: base format {base_format:#04x} is RE-ENCODED to {to:?} because no \
             WebGPU adapter has a PVRTC format at all. The blocks the GPU gets are ours, not \
             the guest's - a second lossy step, roughly 8x the GPU memory, and the only way to \
             show a PVRTC asset through this API"
        );
    } else {
        tracing::warn!(
            target: "vitars::gxm",
            "gxm textures: base format {base_format:#04x} is being RE-ENCODED to {to:?} because \
             this adapter does not accept the block family it is already in. This is a second \
             lossy step on top of the guest's own compression - it buys roughly 8x the GPU \
             memory and costs image quality"
        );
    }
}

/// Report - once per (format, reason) - that a texture WebGPU has a block format for was
/// decoded to RGBA8 anyway.
///
/// Every one of these is megabytes on a device that has none to spare, and each reason has a
/// different fix. Silence here would leave "the working set did not shrink" with no way to tell
/// a passthrough that never fired from one that fired and was not enough.
pub(super) fn report_passthrough_refused(base_format: u32, reason: &'static str) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<(u32, &'static str)>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g
        .get_or_insert_with(HashSet::new)
        .insert((base_format, reason))
    {
        return;
    }
    tracing::warn!(
        target: "vitars::gxm",
        "gxm textures: base format {base_format:#04x} is a block format the GPU could take \
         verbatim, but it is being DECODED to RGBA8 instead because {reason}"
    );
}

/// Box-filter one RGBA8 image down by two, for the mip levels a transcode has to invent when
/// the guest supplied none.
///
/// Area-weighted: destination texel `i` on an axis halved
/// from `src` to `dst` covers `[i*src/dst, (i+1)*src/dst)`,
/// so on an odd dimension the last row and column count at
/// their true weight instead of being dropped. The GPU
/// `halve` shader and `build_mip_chain` are this same
/// filter, arithmetic for arithmetic.
pub fn halve_rgba8(w: u32, h: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let (dw, dh) = ((w / 2).max(1), (h / 2).max(1));
    // Source texels one destination texel covers on an axis,
    // with overlap weights in units of `1/dst` summing to
    // `src`; at most three, since `src` is `2*dst` or
    // `2*dst + 1` (or both 1).
    let gcd = |mut a: u64, mut b: u64| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let spans = |src: u32, dst: u32, i: u32| -> [(u32, u32); 3] {
        let (src, dst, i) = (u64::from(src), u64::from(dst), u64::from(i));
        let (lo, hi) = (i * src, (i + 1) * src);
        let first = lo / dst;
        // Reduced by the axis gcd, as in `build_mip_chain`:
        // an even axis weights 1 and 1.
        let g = gcd(src, dst);
        std::array::from_fn(|k| {
            let j = first + k as u64;
            if j >= src {
                return (0, 0);
            }
            let weight = hi.min((j + 1) * dst).saturating_sub(lo.max(j * dst));
            (j as u32, (weight / g) as u32)
        })
    };
    let total = (u64::from(w) / gcd(u64::from(w), u64::from(dw)))
        * (u64::from(h) / gcd(u64::from(h), u64::from(dh)));
    let all_cols: Vec<_> = (0..dw).map(|x| spans(w, dw, x)).collect();
    let mut dst = vec![0u8; (dw * dh * 4) as usize];
    for y in 0..dh {
        let rows = spans(h, dh, y);
        for x in 0..dw {
            let cols = all_cols[x as usize];
            for c in 0..4usize {
                let mut sum = 0u64;
                for (yy, wy) in rows {
                    if wy == 0 {
                        continue;
                    }
                    for (xx, wx) in cols {
                        if wx == 0 {
                            continue;
                        }
                        let at = src[(yy as usize * w as usize + xx as usize) * 4 + c];
                        sum += u64::from(at) * u64::from(wx) * u64::from(wy);
                    }
                }
                dst[(y as usize * dw as usize + x as usize) * 4 + c] =
                    ((sum + total / 2) / total) as u8;
            }
        }
    }
    (dw, dh, dst)
}

/// Whether a `SceGxmTextureType` selector uses the GPU's Morton (Z-order) swizzled
/// memory layout: `SCE_GXM_TEXTURE_SWIZZLED` (0), `SWIZZLED_ARBITRARY` (5), and both CUBE
/// layouts (2, 7), whose individual faces are swizzled images.
pub fn swizzled_type(tex_type: u32) -> bool {
    matches!(tex_type, 0 | 2 | 5 | 7)
}

/// Whether a `SceGxmTextureType` selector is a CUBE map, whose data holds six faces rather
/// than one image: `SCE_GXM_TEXTURE_CUBE` (2) and `SCE_GXM_TEXTURE_CUBE_ARBITRARY` (7). Both
/// use the swizzled per-face layout [`swizzled_type`] describes.
pub fn cube_type(tex_type: u32) -> bool {
    matches!(tex_type, 2 | 7)
}

/// Interleave the low bits of `x` and `y` (Morton / Z-order) up to the square
/// formed by the smaller dimension, then append the remaining high bits of the
/// larger dimension linearly. This is the GXM swizzle for a power-of-two-padded
/// block grid `pw x ph`, matching how the GPU addresses a SWIZZLED texture.
pub(crate) fn morton_index(mut x: u32, mut y: u32, pw: u32, ph: u32) -> u32 {
    let min_log = pw.min(ph).trailing_zeros();
    let mut index = 0u32;
    for i in 0..min_log {
        index |= ((x >> i) & 1) << (2 * i + 1);
        index |= ((y >> i) & 1) << (2 * i);
    }
    // Strip the interleaved low bits; the remaining bits of the longer axis follow
    // the square in row/column-major order.
    x >>= min_log;
    y >>= min_log;
    let interleaved_bits = 2 * min_log;
    if pw >= ph {
        // Wider than tall: leftover columns tile to the right of the square.
        index | (((y * (pw >> min_log)) + x) << interleaved_bits)
    } else {
        // Taller than wide: leftover rows tile below the square.
        index | (((x * (ph >> min_log)) + y) << interleaved_bits)
    }
}

/// Split [`morton_index`] into a per-COLUMN and a per-ROW table, so that
/// `morton_index(x, y, pw, ph) == xs[x] + ys[y]` exactly for every `x < pw`, `y < ph`.
///
/// # Why this is exact rather than an approximation
/// Both halves of the index are separable, and both compose by OR over DISJOINT bits, which is
/// addition:
/// * the interleaved low half puts `x`'s bits at odd positions and `y`'s at even ones, so the
///   two never collide;
/// * the leftover-tiling high half is `((y_hi * cols) + x_hi) << 2*min_log` (or the transpose),
///   which is a sum of one term in `x` and one in `y`, and sits entirely above the low bits.
///
/// # Why it is worth a table
/// `morton_index` runs a loop over `min_log` bits - about ten iterations for a 1024-wide level -
/// and the callers that matter run it ONCE PER TEXEL, twice for a paletted expand (source and
/// destination). MEASURED with a V8 sampling profile of the browser worker on the golf title:
/// `texel_element` alone was **30.5% of the whole thread** and the iterator inside it another
/// **31.9%**, against 4.6 ms of actual rendering. With the tables the interleave is paid once
/// per row and once per column instead of once per texel.
pub(crate) fn morton_tables(pw: u32, ph: u32, w: u32, h: u32) -> (Vec<u32>, Vec<u32>) {
    let min_log = pw.min(ph).trailing_zeros();
    let wide = pw >= ph;
    // Columns of the leftover strip, in whole squares - the same `pw >> min_log` /
    // `ph >> min_log` the scalar form multiplies by.
    let step = if wide { pw >> min_log } else { ph >> min_log };
    let mut xs = Vec::with_capacity(w as usize);
    for x in 0..w {
        let mut v = 0u32;
        for i in 0..min_log {
            v |= ((x >> i) & 1) << (2 * i + 1);
        }
        let hi = x >> min_log;
        v |= (if wide { hi } else { hi * step }) << (2 * min_log);
        xs.push(v);
    }
    let mut ys = Vec::with_capacity(h as usize);
    for y in 0..h {
        let mut v = 0u32;
        for i in 0..min_log {
            v |= ((y >> i) & 1) << (2 * i);
        }
        let hi = y >> min_log;
        v |= (if wide { hi * step } else { hi }) << (2 * min_log);
        ys.push(v);
    }
    (xs, ys)
}

/// Expand a 16-bit 5:6:5 color to RGB8.
pub(super) fn rgb565(c: u16) -> [u8; 3] {
    let r = ((c >> 11) & 0x1f) as u32;
    let g = ((c >> 5) & 0x3f) as u32;
    let b = (c & 0x1f) as u32;
    [
        (r * 255 / 31) as u8,
        (g * 255 / 63) as u8,
        (b * 255 / 31) as u8,
    ]
}

/// Decode a whole ETC1 block (`0x84`) to opaque RGBA texels, zero-padding a short block
/// the way the BC decoder reads past its end.
fn decode_etc1_block(block: &[u8]) -> [[u8; 4]; 16] {
    let mut b = [0u8; 8];
    b[..block.len().min(8)].copy_from_slice(&block[..block.len().min(8)]);
    crate::etcenc::decode_etc1_block(&b).map(|[r, g, b]| [r, g, b, 255])
}

/// Decode one texel `(px, py)` in `[0,4)` from a 4x4 block. Handles ETC1 (`0x84`,
/// opaque RGB), BC1
/// (`0x85`, 8-byte block, optional 1-bit alpha), BC2 (`0x86`, explicit 4-bit
/// alpha), BC3 (`0x87`, interpolated alpha) and BC4/BC5 (`0x88`..`0x8b`, one/two
/// channels, unsigned or signed). Returns the decoded lanes pre-swizzle: RGBA for
/// BC1-BC3, `[r, 0, 0, 255]` for BC4 and `[r, g, 0, 255]` for BC5, which the caller
/// routes through SWIZZLE1/SWIZZLE2 (see [`bc_swizzle`]).
pub(crate) fn decode_bc_texel(block: &[u8], base_format: u32, px: u32, py: u32) -> [u8; 4] {
    let t = (py * 4 + px) as usize;
    if base_format == 0x84 {
        return decode_etc1_block(block)[t];
    }
    if (0x88..=0x8b).contains(&base_format) {
        let signed = base_format % 2 == 1;
        let r = bc4_palette(block, 0, signed)[bc4_code(block, 0, t)];
        let g = if base_format >= 0x8a {
            bc4_palette(block, 8, signed)[bc4_code(block, 8, t)]
        } else {
            0
        };
        return [r, g, 0, 255];
    }
    // The BC1 color sub-block sits after the 8-byte alpha block for BC2/BC3.
    let color_off = if base_format == 0x85 { 0 } else { 8 };
    let g = |i: usize| -> u8 { *block.get(i).unwrap_or(&0) };
    let c0 = u16::from_le_bytes([g(color_off), g(color_off + 1)]);
    let c1 = u16::from_le_bytes([g(color_off + 2), g(color_off + 3)]);
    let e0 = rgb565(c0);
    let e1 = rgb565(c1);
    let idx = (g(color_off + 4 + t / 4) >> ((t % 4) * 2)) & 0x3;
    // BC1 with c0 <= c1 selects the 3-color + punch-through-alpha mode; BC2/BC3
    // colors always use the 4-color interpolation.
    let punchthrough = base_format == 0x85 && c0 <= c1;
    let mix = |a: [u8; 3], b: [u8; 3], na: u32, nb: u32, d: u32| -> [u8; 3] {
        [
            ((a[0] as u32 * na + b[0] as u32 * nb) / d) as u8,
            ((a[1] as u32 * na + b[1] as u32 * nb) / d) as u8,
            ((a[2] as u32 * na + b[2] as u32 * nb) / d) as u8,
        ]
    };
    let rgb = match idx {
        0 => e0,
        1 => e1,
        2 if punchthrough => mix(e0, e1, 1, 1, 2),
        2 => mix(e0, e1, 2, 1, 3),
        _ if punchthrough => [0, 0, 0],
        _ => mix(e0, e1, 1, 2, 3),
    };
    let a = match base_format {
        // BC1: opaque, except the punch-through index in 3-color mode.
        0x85 => {
            if punchthrough && idx == 3 {
                0
            } else {
                255
            }
        }
        // BC2: 4-bit alpha per texel, two texels per byte, low nibble first.
        0x86 => {
            let byte = g(t / 2);
            let a4 = if t.is_multiple_of(2) {
                byte & 0xf
            } else {
                byte >> 4
            };
            (a4 as u32 * 255 / 15) as u8
        }
        // BC3: two 8-bit endpoints + 3-bit interpolation indices.
        0x87 => bc3_alpha(block, t),
        _ => 255,
    };
    [rgb[0], rgb[1], rgb[2], a]
}

/// Decode a whole ETC1/BC block to its sixteen texels at once, lanes as [`decode_bc_texel`].
///
/// THE ENDPOINTS ARE A PROPERTY OF THE BLOCK AND WERE BEING DERIVED PER TEXEL.
///
/// [`decode_bc_texel`] re-reads both 565 endpoints, re-expands them, re-decides the
/// punch-through mode and re-interpolates the palette entry it needs - and for BC3 re-reads
/// the two alpha endpoints as well - for EVERY ONE of a block's sixteen texels. The block
/// walker called it sixteen times per block, so all of that ran sixteen times to produce four
/// colours and eight alphas that do not change inside a block.
///
/// It matters most on the device that needs it most: a phone GPU with no BC support decodes
/// every compressed guest texture on the CPU [[vitars-phone-gpu-has-no-bc]], and MEASURED on
/// a retail golf title under that rig (`VITARS_NO_BC=1`) the BC families are **95.9 MB of
/// the run's 270.5 MB of texture decode**.
///
/// The per-texel entry point stays: it is what a single-texel sampler read
/// ([`texel_rgba_face`], [`texture_mean_rgb`]) uses, and it is the oracle this is asserted
/// against by `the_block_decoder_matches_the_per_texel_one`.
pub(super) fn decode_bc_block(block: &[u8], base_format: u32) -> [[u8; 4]; 16] {
    if base_format == 0x84 {
        return decode_etc1_block(block);
    }
    if (0x88..=0x8b).contains(&base_format) {
        let signed = base_format % 2 == 1;
        let red = bc4_palette(block, 0, signed);
        let green = (base_format >= 0x8a).then(|| bc4_palette(block, 8, signed));
        let mut out = [[0u8; 4]; 16];
        for (t, texel) in out.iter_mut().enumerate() {
            let g = green.map_or(0, |p| p[bc4_code(block, 8, t)]);
            *texel = [red[bc4_code(block, 0, t)], g, 0, 255];
        }
        return out;
    }
    let color_off = if base_format == 0x85 { 0 } else { 8 };
    let g = |i: usize| -> u8 { *block.get(i).unwrap_or(&0) };
    let c0 = u16::from_le_bytes([g(color_off), g(color_off + 1)]);
    let c1 = u16::from_le_bytes([g(color_off + 2), g(color_off + 3)]);
    let (e0, e1) = (rgb565(c0), rgb565(c1));
    let punchthrough = base_format == 0x85 && c0 <= c1;
    let mix = |a: [u8; 3], b: [u8; 3], na: u32, nb: u32, d: u32| -> [u8; 3] {
        [
            ((a[0] as u32 * na + b[0] as u32 * nb) / d) as u8,
            ((a[1] as u32 * na + b[1] as u32 * nb) / d) as u8,
            ((a[2] as u32 * na + b[2] as u32 * nb) / d) as u8,
        ]
    };
    // The four colour entries, in index order, exactly as the per-texel `match idx` picks
    // them - including the 3-colour mode's black fourth entry.
    let palette: [[u8; 3]; 4] = if punchthrough {
        [e0, e1, mix(e0, e1, 1, 1, 2), [0, 0, 0]]
    } else {
        [e0, e1, mix(e0, e1, 2, 1, 3), mix(e0, e1, 1, 2, 3)]
    };
    // ...and the eight BC3 alpha entries, on the same terms.
    let (a0, a1) = (g(0), g(1));
    let (a0i, a1i) = (a0 as u32, a1 as u32);
    let alpha: [u8; 8] = if a0 > a1 {
        [
            a0,
            a1,
            ((6 * a0i + a1i) / 7) as u8,
            ((5 * a0i + 2 * a1i) / 7) as u8,
            ((4 * a0i + 3 * a1i) / 7) as u8,
            ((3 * a0i + 4 * a1i) / 7) as u8,
            ((2 * a0i + 5 * a1i) / 7) as u8,
            ((a0i + 6 * a1i) / 7) as u8,
        ]
    } else {
        [
            a0,
            a1,
            ((4 * a0i + a1i) / 5) as u8,
            ((3 * a0i + 2 * a1i) / 5) as u8,
            ((2 * a0i + 3 * a1i) / 5) as u8,
            ((a0i + 4 * a1i) / 5) as u8,
            0,
            255,
        ]
    };
    let mut out = [[0u8; 4]; 16];
    for (t, texel) in out.iter_mut().enumerate() {
        let idx = ((g(color_off + 4 + t / 4) >> ((t % 4) * 2)) & 0x3) as usize;
        let rgb = palette[idx];
        let a = match base_format {
            0x85 => {
                if punchthrough && idx == 3 {
                    0
                } else {
                    255
                }
            }
            0x86 => {
                let byte = g(t / 2);
                let a4 = if t % 2 == 0 { byte & 0xf } else { byte >> 4 };
                (a4 as u32 * 255 / 15) as u8
            }
            0x87 => {
                let bit = t * 3;
                let byte = 2 + bit / 8;
                let raw = (g(byte) as u32) | ((g(byte + 1) as u32) << 8);
                alpha[((raw >> (bit % 8)) & 0x7) as usize]
            }
            _ => 255,
        };
        *texel = [rgb[0], rgb[1], rgb[2], a];
    }
    out
}

/// Decode the interpolated alpha of texel `t` from a BC3 (DXT5) 16-byte block.
pub(super) fn bc3_alpha(block: &[u8], t: usize) -> u8 {
    let a0 = *block.first().unwrap_or(&0);
    let a1 = *block.get(1).unwrap_or(&0);
    // 16 texels x 3-bit indices packed little-endian across bytes 2..8.
    let bit = t * 3;
    let byte = 2 + bit / 8;
    let shift = bit % 8;
    let raw = (*block.get(byte).unwrap_or(&0) as u32)
        | ((*block.get(byte + 1).unwrap_or(&0) as u32) << 8);
    let code = ((raw >> shift) & 0x7) as u8;
    let (a0i, a1i) = (a0 as u32, a1 as u32);
    match code {
        0 => a0,
        1 => a1,
        c if a0 > a1 => (((8 - c as u32) * a0i + (c as u32 - 1) * a1i) / 7) as u8,
        6 => 0,
        7 => 255,
        c => (((6 - c as u32) * a0i + (c as u32 - 1) * a1i) / 5) as u8,
    }
}

/// The eight values one BC4 channel block (at byte `off`) can decode to, in code order.
///
/// The published RGTC rules (Khronos `EXT_texture_compression_rgtc`): two endpoints,
/// then six interpolated values over sevenths when `e0 > e1`, else four over fifths
/// with codes 6/7 pinned to the range ends. The signed form compares and interpolates
/// as `i8` - an endpoint of -128 reads as -127, the -1.0 of the format - and reduces
/// onto the unsigned seam the way [`snorm16_to_u8`] does, negatives clamped to zero.
/// Reads zeros past the end of a short block, like the rest of this decoder.
fn bc4_palette(block: &[u8], off: usize, signed: bool) -> [u8; 8] {
    let g = |i: usize| -> u8 { *block.get(off + i).unwrap_or(&0) };
    if signed {
        bc4_signed_ramp(block, off).map(|v| {
            if v <= 0 {
                0
            } else {
                ((v * 255 + 63) / 127) as u8
            }
        })
    } else {
        let (a, b) = (g(0) as u32, g(1) as u32);
        let ramp: [u32; 8] = if a > b {
            [
                a,
                b,
                (6 * a + b) / 7,
                (5 * a + 2 * b) / 7,
                (4 * a + 3 * b) / 7,
                (3 * a + 4 * b) / 7,
                (2 * a + 5 * b) / 7,
                (a + 6 * b) / 7,
            ]
        } else {
            [
                a,
                b,
                (4 * a + b) / 5,
                (3 * a + 2 * b) / 5,
                (2 * a + 3 * b) / 5,
                (a + 4 * b) / 5,
                0,
                255,
            ]
        };
        ramp.map(|v| v as u8)
    }
}

/// The signed ramp itself, in `i8` units: the one interpolation both the
/// byte reduction above and the half seam below read, so the two spellings
/// of a signed sample cannot drift. An endpoint of -128 reads as -127.
fn bc4_signed_ramp(block: &[u8], off: usize) -> [i32; 8] {
    let g = |i: usize| -> i8 { *block.get(off + i).unwrap_or(&0) as i8 };
    let (e0, e1) = (g(0), g(1));
    let (a, b) = (e0.max(-127) as i32, e1.max(-127) as i32);
    if e0 > e1 {
        [
            a,
            b,
            (6 * a + b) / 7,
            (5 * a + 2 * b) / 7,
            (4 * a + 3 * b) / 7,
            (3 * a + 4 * b) / 7,
            (2 * a + 5 * b) / 7,
            (a + 6 * b) / 7,
        ]
    } else {
        [
            a,
            b,
            (4 * a + b) / 5,
            (3 * a + 2 * b) / 5,
            (2 * a + 3 * b) / 5,
            (a + 4 * b) / 5,
            -127,
            127,
        ]
    }
}

/// The signed ramp as sample values: -127 is -1.0, as the format spells it.
fn bc4_signed_palette(block: &[u8], off: usize) -> [f32; 8] {
    bc4_signed_ramp(block, off).map(|v| v as f32 / 127.0)
}

/// One signed BC4/BC5 block's sixteen texels, lanes pre-swizzle as
/// [`decode_bc_block`] spells them, values unclamped.
fn decode_bc_block_signed(block: &[u8], base_format: u32) -> [[f32; 4]; 16] {
    let red = bc4_signed_palette(block, 0);
    let green = (base_format >= 0x8a).then(|| bc4_signed_palette(block, 8));
    let mut out = [[0.0; 4]; 16];
    for (t, texel) in out.iter_mut().enumerate() {
        let g = green.map_or(0.0, |p| p[bc4_code(block, 8, t)]);
        *texel = [red[bc4_code(block, 0, t)], g, 0.0, 1.0];
    }
    out
}

/// Texel `t`'s 3-bit code in the BC4 channel block at byte `off`: sixteen codes
/// packed little-endian across bytes 2..8, the BC3 alpha layout.
fn bc4_code(block: &[u8], off: usize, t: usize) -> usize {
    let bit = t * 3;
    let byte = off + 2 + bit / 8;
    let raw = (*block.get(byte).unwrap_or(&0) as u32)
        | ((*block.get(byte + 1).unwrap_or(&0) as u32) << 8);
    ((raw >> (bit % 8)) & 0x7) as usize
}

/// Route a decoded block texel's lanes to straight RGBA per its GXM channel swizzle:
/// SWIZZLE4 for ETC1 and the four-channel BC1-BC3, SWIZZLE1 for BC4, SWIZZLE2 for BC5 - the
/// same split the uncompressed one/two-channel formats take.
fn bc_swizzle(base_format: u32, c: [u8; 4], swizzle: u32) -> [u8; 4] {
    match base_format {
        0x88 | 0x89 => swizzle1(c[0], swizzle),
        0x8a | 0x8b => swizzle2(c[0], c[1], swizzle),
        _ => swizzle4(c[0], c[1], c[2], c[3], swizzle),
    }
}

/// [`bc_swizzle`] for the signed forms on the half seam: SWIZZLE1 for
/// BC4S, SWIZZLE2 for BC5S, fills at 0.0/1.0 where the byte form fills
/// 0/255. The selector tables mirror [`swizzle1`] / [`swizzle2`].
fn bc_swizzle_f32(base_format: u32, c: [f32; 4], swizzle: u32) -> [f32; 4] {
    let (r, g) = (c[0], c[1]);
    if base_format == 0x89 {
        match swizzle {
            1 => [r, 0.0, 0.0, 0.0],
            2 => [r, 1.0, 1.0, 1.0],
            3 => [r, r, r, r],
            4 => [r, r, r, 0.0],
            5 => [r, r, r, 1.0],
            6 => [0.0, 0.0, 0.0, r],
            7 => [1.0, 1.0, 1.0, r],
            _ => [r, 0.0, 0.0, 1.0],
        }
    } else {
        match swizzle {
            1 => [r, g, 0.0, 0.0],
            2 => [r, r, r, g],
            3 => [g, g, g, r],
            4 => [r, g, r, g],
            5 => [g, r, 0.0, 0.0],
            _ => [r, g, 0.0, 1.0],
        }
    }
}

/// The mean RGB (each channel in [0,1]) of a captured texture, decoded through the exact
/// per-texel path the sampler uses. Used to reduce a small `diffuseAmbientMap` irradiance
/// probe to a single flat ambient colour for the lit material model. Samples on a bounded
/// grid (at most ~32x32 taps) so a large texture costs no more than a small one. Returns
/// `None` for an empty or undecodable texture (the caller keeps its default ambient).
pub fn texture_mean_rgb(t: &BoundTexture) -> Option<[f32; 3]> {
    if t.width == 0 || t.height == 0 || block_layout(t.base_format).is_none() {
        return None;
    }
    let steps_x = t.width.min(32);
    let steps_y = t.height.min(32);
    let (mut r, mut g, mut b) = (0f32, 0f32, 0f32);
    let mut n = 0f32;
    for sy in 0..steps_y {
        for sx in 0..steps_x {
            let x = sx * t.width / steps_x;
            let y = sy * t.height / steps_y;
            let px = texel_rgba(t, x.min(t.width - 1), y.min(t.height - 1));
            r += px[0] as f32;
            g += px[1] as f32;
            b += px[2] as f32;
            n += 1.0;
        }
    }
    if n == 0.0 {
        return None;
    }
    Some([r / n / 255.0, g / n / 255.0, b / n / 255.0])
}

/// Point-sample a captured texture at normalized `(u, v)` (REPEAT wrap) and decode
/// the texel to straight RGBA8. Covers the uncompressed formats a 2D title uses;
/// an unknown format returns opaque magenta so it is visible, not silent.
pub(super) fn sample_texture(t: &BoundTexture, u: f32, v: f32) -> [u8; 4] {
    if t.width == 0 || t.height == 0 {
        report_degenerate_texture("sample_texture", t);
        return [255, 0, 255, 255];
    }
    // Honor the guest-set magnification filter (SceGxmTextureFilter: 0 = POINT,
    // 1 = LINEAR). LINEAR is what UI/font-atlas text is drawn with; point-sampling it
    // at sub-native scale breaks thin glyph strokes.
    const SCE_GXM_TEXTURE_FILTER_LINEAR: u32 = 1;
    if t.mag_filter == SCE_GXM_TEXTURE_FILTER_LINEAR {
        return sample_texture_bilinear(t, u, v);
    }
    // POINT: nearest texel, REPEAT wrap (fractional part into [0, 1)).
    let uu = u - u.floor();
    let vv = v - v.floor();
    let x = ((uu * t.width as f32) as i64).clamp(0, t.width as i64 - 1) as u32;
    let y = ((vv * t.height as f32) as i64).clamp(0, t.height as i64 - 1) as u32;
    texel_rgba(t, x, y)
}

/// Bilinear texel fetch: the four texels around the sample point, lerped by the
/// sub-texel fraction. Texel centers sit at integer+0.5, so the sample coordinate is
/// `uv * size - 0.5`; the four integer taps wrap REPEAT (matching the point path's
/// REPEAT assumption, and what a 2D title's tiled/atlas textures use).
pub(super) fn sample_texture_bilinear(t: &BoundTexture, u: f32, v: f32) -> [u8; 4] {
    let uu = u - u.floor();
    let vv = v - v.floor();
    let fx = uu * t.width as f32 - 0.5;
    let fy = vv * t.height as f32 - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let dx = fx - x0;
    let dy = fy - y0;
    // REPEAT-wrap an integer texel coordinate into range.
    let wrap = |c: i64, n: u32| -> u32 { c.rem_euclid(n as i64) as u32 };
    let x0i = wrap(x0 as i64, t.width);
    let x1i = wrap(x0 as i64 + 1, t.width);
    let y0i = wrap(y0 as i64, t.height);
    let y1i = wrap(y0 as i64 + 1, t.height);
    let c00 = texel_rgba(t, x0i, y0i);
    let c10 = texel_rgba(t, x1i, y0i);
    let c01 = texel_rgba(t, x0i, y1i);
    let c11 = texel_rgba(t, x1i, y1i);
    let mut out = [0u8; 4];
    for ch in 0..4 {
        let top = c00[ch] as f32 * (1.0 - dx) + c10[ch] as f32 * dx;
        let bot = c01[ch] as f32 * (1.0 - dx) + c11[ch] as f32 * dx;
        out[ch] = (top * (1.0 - dy) + bot * dy).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Decode a whole captured texture to a tightly-packed linear RGBA8 image at its
/// native `width x height`, using the exact per-texel decode the software sampler
/// uses. This is the seam the wgpu backend samples through: the format/swizzle/BC/
/// Morton complexity stays here (one tested place), and the GPU sees a plain
/// `Rgba8Unorm` image it can point-sample with a REPEAT sampler for the identical
/// result. Returns `(width, height, rgba)`; a zero-sized texture yields a 1x1 opaque
/// magenta so an unexpected empty binding is visible rather than a GPU error.
///
/// Callers that must handle the 64-bit half-float family exactly want
/// [`decode_texture_seam`]: this one narrows it back to bytes, which is right for a
/// screenshot or a colour probe and wrong for a texture whose texels are data.
pub fn decode_texture_rgba8(t: &BoundTexture) -> (u32, u32, Vec<u8>) {
    let (w, h, data, seam) = decode_texture_seam(t);
    match seam {
        TexelSeam::Rgba8 => (w, h, data),
        // Narrow, and say so in the only way that survives: the values are still right, only
        // coarser. A caller wanting the exact lanes has the function above.
        TexelSeam::Rgba16Float => (
            w,
            h,
            data.chunks_exact(2)
                .map(|c| {
                    let v = half_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    (v.clamp(0.0, 1.0) * 255.0).round() as u8
                })
                .collect(),
        ),
        // Two float lanes -> (r, g, 0, 1), narrowed the same way.
        TexelSeam::Rg32Float => (
            w,
            h,
            data.chunks_exact(8)
                .flat_map(|c| {
                    let f = |i: usize| f32::from_le_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
                    let n = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                    [n(f(0)), n(f(4)), 0, 255]
                })
                .collect(),
        ),
    }
}

/// The full-precision decode: `(width, height, texels, the layout they are in)`.
pub fn decode_texture_seam(t: &BoundTexture) -> (u32, u32, Vec<u8>, TexelSeam) {
    decode_texture_rgba8_counted(t, &mut BuildWork::default())
}

/// [`decode_texture_rgba8`], recording which path decoded it. See [`BuildWork`].
/// The seam a guest base format decodes ONTO - see
/// [`TexelSeam::for_base_format`], the one table the
/// builder, the overlay and the conversion gates share.
/// Float and signed formats widen to half lanes: through
/// the byte seam their values past one, below a byte
/// step and below zero clamped to `[0, 1]`, which a
/// tone-map read as black. `0x1e` (F32F32) keeps its
/// exact 32-bit lanes on the third seam.
pub fn seam_for_format(base_format: u32) -> TexelSeam {
    TexelSeam::for_base_format(base_format)
}

/// The `(width, height, seam)` a decode of `t` WOULD produce, without performing it.
///
/// Every caller of the decode used all three of those and then, in the shipped configuration,
/// discarded the pixels ([`vitars_platform::gpu::Texels`]). They are pure metadata - the seam
/// comes from the base format and the dimensions are the guest's - so nothing has to be decoded
/// to know them. The 1x1 case mirrors [`decode_texture_rgba8_counted`]'s magenta placeholder
/// exactly, because a zero-sized texture must report the shape its texels will actually be in.
pub fn decoded_texture_shape(t: &BoundTexture) -> (u32, u32, TexelSeam) {
    if t.width == 0 || t.height == 0 {
        return (1, 1, TexelSeam::Rgba8);
    }
    (t.width, t.height, seam_for_format(t.base_format))
}

/// What one decode-cache entry will hold, priced WITHOUT forcing the decode.
///
/// # Why this is a prediction and not a measurement
/// The obvious implementation is `rgba.len()`, and it is the one that was here. Under
/// [`vitars_platform::gpu::Texels`] reading that length IS the decode, so an accounting call
/// would perform the work the accounting exists to avoid - the instrument destroying its own
/// subject.
///
/// So the price is derived from the shape instead. A texture the adapter will take as BLOCKS is
/// priced at the blocks, because its texels are never produced; anything else is priced at the
/// full expansion it will be read through, mips included, which is what the uploader will hold.
///
/// It can be wrong in one direction and it is worth naming: a texture handed over compressed
/// that some DIAGNOSTIC then reads (the vertex-texture clip probe, `VITARS_GXP_INPUTS`) does
/// materialise its texels, and this under-prices it until it is re-inserted. That is bounded by
/// the number of textures a probe touches, and the alternative - pricing every compressed
/// texture as if it were expanded - would put back exactly the inflated working set that made
/// the cache thrash.
pub(super) fn predicted_texture_bytes(
    width: u32,
    height: u32,
    faces: u32,
    texel: TexelSeam,
    compressed: Option<&CompressedUpload>,
    guest_levels: u32,
) -> usize {
    if let Some(c) = compressed
        && c.format.family() == vitars_platform::gpu::block_family()
    {
        return c.byte_len();
    }
    let level0 = (width.max(1) as usize)
        * (height.max(1) as usize)
        * (faces.max(1) as usize)
        * texel.bytes_per_texel();
    // The same 4/3 the uploader's own budget uses for a chain it builds, and the same reason:
    // rounding UP is the safe direction for a budget. A
    // float texture holds a chain only where the guest
    // authored one.
    if texel == TexelSeam::Rgba8 || guest_levels > 1 {
        level0 * 4 / 3
    } else {
        level0
    }
}

pub(super) fn decode_texture_rgba8_counted(
    t: &BoundTexture,
    work: &mut BuildWork,
) -> (u32, u32, Vec<u8>, TexelSeam) {
    let seam = seam_for_format(t.base_format);
    if t.width == 0 || t.height == 0 {
        // A 1x1 MAGENTA TEXEL STRETCHED OVER A QUAD IS A SOLID MAGENTA RECTANGLE, and this
        // path used to do it in complete silence - no report, no counter, nothing to grep.
        // The sibling `report_undecodable_texture_format` has said which FORMAT it could not
        // decode since it was written; a texture with no EXTENT said nothing at all, so the two
        // indistinguishable on-screen symptoms had one diagnosable cause and one undiagnosable
        // one [[vitars-fast-fail-no-silent-success]].
        report_degenerate_texture("decode_texture_rgba8_counted", t);
        return (1, 1, vec![255, 0, 255, 255], TexelSeam::Rgba8);
    }
    if seam == TexelSeam::Rgba16Float {
        return decode_texture_rgba16f(t, work);
    }
    if seam == TexelSeam::Rg32Float {
        return decode_texture_rg32f(t, work);
    }
    if t.base_format == YUV420P2 || t.base_format == YUV420P3 {
        return decode_texture_yuv420(t, work);
    }
    if t.base_format == YUV422 {
        return decode_texture_yuv422(t, work);
    }
    // A cube map decodes to its six faces stacked in `BoundTexture::faces` order, which is the
    // layer order the GPU binds them in.
    let faces = t.faces.max(1);
    let mut rgba = vec![0u8; (t.width * t.height * faces * 4) as usize];
    for f in 0..faces {
        let face_out = (f * t.width * t.height * 4) as usize;
        let face_len = (t.width * t.height * 4) as u64;
        DECODE_BY_FORMAT.lock().unwrap()[(t.base_format & 0xff) as usize] += face_len;
        if decode_face_fast(t, f, &mut rgba[face_out..]) {
            work.tex_out_blockwise += face_len;
            continue;
        }
        work.tex_out_per_texel += face_len;
        let mut o = face_out;
        for y in 0..t.height {
            for x in 0..t.width {
                rgba[o..o + 4].copy_from_slice(&texel_rgba_face(t, f, x, y));
                o += 4;
            }
        }
    }
    (t.width, t.height, rgba, TexelSeam::Rgba8)
}

/// Decode a two-plane 4:2:0 texture - a decoded video frame - to RGBA8.
///
/// # Why the conversion happens HERE rather than in a shader
///
/// The hardware sampler converts YUV to RGB on the way to the fragment program: the guest's
/// shader reads ordinary colour and knows nothing about planes. Converting on upload puts
/// the conversion in exactly that place, so no shader, bind-group layout or sampler
/// declaration has to change - a two-plane texture arrives at the recompiler as the same
/// `Two`-dimensional RGBA texture as everything else.
///
/// # What the matrix is, and what is assumed
///
/// The swizzle field selects the channel order (YUV or YVU) and WHICH of two conversion
/// profiles applies (`CSC0`/`CSC1`); the profiles themselves are set per context by
/// `sceGxmSetYuvProfile`. A title that never calls it - and this one does not - leaves both
/// at the default, `SCE_GXM_YUV_PROFILE_BT601_STANDARD`: BT.601 coefficients over the
/// studio-swing ranges (luma 16..235, chroma 16..240). That default is the ASSUMPTION here,
/// and it is reported once; the channel order is read, not assumed.
pub(super) fn decode_texture_yuv420(
    t: &BoundTexture,
    work: &mut BuildWork,
) -> (u32, u32, Vec<u8>, TexelSeam) {
    let (w, h) = (t.width, t.height);
    let three_plane = t.base_format == YUV420P3;
    // A LINEAR_STRIDED texture's pitch is the explicit luma stride it was bound with;
    // every other type is laid out at the 8-texel row alignment.
    let strided = t.tex_type == 6 && t.stride != 0;
    let luma_stride = if strided { t.stride as usize } else { align_up_to(w, 8) as usize };
    // Two-plane chroma is interleaved Cb/Cr pairs; three-plane chroma is a Cb plane
    // followed by a Cr plane, each one byte per chroma sample. Strided chroma pitch
    // scales with the luma pitch: a full row of pairs, or half a row per plane.
    let chroma_stride = if strided {
        if three_plane { luma_stride / 2 } else { luma_stride }
    } else {
        align_up_to(w.div_ceil(2), 8) as usize * if three_plane { 1 } else { 2 }
    };
    let chroma_base = luma_stride * h as usize;
    let cr_base = chroma_base + chroma_stride * (h as usize).div_ceil(2);
    // Bits 12..13 of the format word: bit 12 swaps Cb and Cr, bit 13 selects the second
    // conversion profile. Only the swap changes anything here - see the doc comment.
    let swizzle = (t.swizzle >> 12) & 0x3;
    let swapped = swizzle & 1 != 0;
    let profile = t.yuv_profile.min(3) as usize;
    report_yuv_profile(t.base_format, t.swizzle, profile);

    let (w_us, h_us) = (w as usize, h as usize);
    let mut rgba = vec![0u8; w_us * h_us * 4];
    let px = &t.pixels[..];
    // The FAST path: this walks whole rows through slices, and the counter has to say so or
    // the working-set report keeps calling the most expensive texture in the frame cheap.
    work.tex_out_blockwise += (w_us * h_us * 4) as u64;
    DECODE_BY_FORMAT.lock().unwrap()[(t.base_format & 0xff) as usize] += (w_us * h_us * 4) as u64;

    // TWO ROWS AND TWO COLUMNS AT A TIME, THROUGH SLICES.
    //
    // A video frame is re-decoded EVERY frame - its content changes, so no cache can help -
    // which makes this the one texture conversion whose cost is paid sixty times a second.
    // MEASURED on a phone, when this was a per-pixel loop with a bounds-checked read per
    // sample: 336 MB of conversion over one run and 7.7 ms in the worst frame's `prepare`,
    // which was the single largest render cost on the device.
    //
    // Each chroma sample serves a 2x2 group, so the group is the unit: the chroma pair is
    // read and converted ONCE and applied to four luma samples, and the row slices are taken
    // outside the inner loop so the bounds checks are hoisted out of it.
    let tables = &YUV_TABLES[profile];
    for cy in 0..h_us.div_ceil(2) {
        let chroma = chroma_base + cy * chroma_stride;
        let chroma_len = (w_us.div_ceil(2)) * if three_plane { 1 } else { 2 };
        let Some(chroma_row) = px.get(chroma..chroma + chroma_len) else {
            break;
        };
        let cr_row = if three_plane {
            let cr = cr_base + cy * chroma_stride;
            match px.get(cr..cr + chroma_len) {
                Some(row) => row,
                None => break,
            }
        } else {
            chroma_row
        };
        for dy in 0..2 {
            let y = cy * 2 + dy;
            if y >= h_us {
                break;
            }
            let Some(luma_row) = px.get(y * luma_stride..y * luma_stride + w_us) else {
                break;
            };
            let out_row = &mut rgba[y * w_us * 4..(y + 1) * w_us * 4];
            for cx in 0..w_us.div_ceil(2) {
                let (a, b) = if three_plane {
                    (chroma_row[cx], cr_row[cx])
                } else {
                    (chroma_row[cx * 2], chroma_row[cx * 2 + 1])
                };
                let (cb, cr) = if swapped { (b, a) } else { (a, b) };
                // The three chroma contributions, per chroma sample rather than per pixel.
                let (r_off, g_off, b_off) = (
                    tables.cr_r[cr as usize],
                    tables.cb_g[cb as usize] + tables.cr_g[cr as usize],
                    tables.cb_b[cb as usize],
                );
                for dx in 0..2 {
                    let x = cx * 2 + dx;
                    if x >= w_us {
                        break;
                    }
                    let y_term = tables.luma[luma_row[x] as usize];
                    let px_out = &mut out_row[x * 4..x * 4 + 4];
                    px_out[0] = clamp8(y_term + r_off);
                    px_out[1] = clamp8(y_term + g_off);
                    px_out[2] = clamp8(y_term + b_off);
                    px_out[3] = 255;
                }
            }
        }
    }
    (w, h, rgba, TexelSeam::Rgba8)
}

/// Decode a packed 4:2:2 texture to RGBA8. Each four-byte group holds two luma
/// samples and one chroma pair; the swizzle's low two bits name the byte order
/// (`YUYV`, `YVYU`, `UYVY`, `VYUY`) and bit 14 the conversion slot, whose profile
/// arrives in `t.yuv_profile` like the planar forms.
pub(super) fn decode_texture_yuv422(
    t: &BoundTexture,
    work: &mut BuildWork,
) -> (u32, u32, Vec<u8>, TexelSeam) {
    let (w, h) = (t.width as usize, t.height as usize);
    let stride = if t.tex_type == 6 && t.stride != 0 {
        t.stride as usize
    } else {
        align_up_to(t.width, 8) as usize * 2
    };
    let order = (t.swizzle >> 12) & 0x3;
    let profile = t.yuv_profile.min(3) as usize;
    report_yuv_profile(t.base_format, t.swizzle, profile);
    let tables = &YUV_TABLES[profile];
    let mut rgba = vec![0u8; w * h * 4];
    work.tex_out_blockwise += (w * h * 4) as u64;
    DECODE_BY_FORMAT.lock().unwrap()[(t.base_format & 0xff) as usize] += (w * h * 4) as u64;
    for y in 0..h {
        let Some(row) = t.pixels.get(y * stride..y * stride + w.div_ceil(2) * 4) else {
            break;
        };
        let out_row = &mut rgba[y * w * 4..(y + 1) * w * 4];
        for cx in 0..w.div_ceil(2) {
            let g = &row[cx * 4..cx * 4 + 4];
            let (y0, y1, cb, cr) = match order {
                0 => (g[0], g[2], g[1], g[3]),
                1 => (g[0], g[2], g[3], g[1]),
                2 => (g[1], g[3], g[0], g[2]),
                _ => (g[1], g[3], g[2], g[0]),
            };
            let (r_off, g_off, b_off) = (
                tables.cr_r[cr as usize],
                tables.cb_g[cb as usize] + tables.cr_g[cr as usize],
                tables.cb_b[cb as usize],
            );
            for (dx, luma) in [y0, y1].into_iter().enumerate() {
                let x = cx * 2 + dx;
                if x >= w {
                    break;
                }
                let y_term = tables.luma[luma as usize];
                let px_out = &mut out_row[x * 4..x * 4 + 4];
                px_out[0] = clamp8(y_term + r_off);
                px_out[1] = clamp8(y_term + g_off);
                px_out[2] = clamp8(y_term + b_off);
                px_out[3] = 255;
            }
        }
    }
    (t.width, t.height, rgba, TexelSeam::Rgba8)
}

/// One YUV conversion, precomputed per input byte - see [`YUV_PROFILES`].
///
/// Every term is a function of ONE sample, so all of them fit in 256-entry tables and the
/// per-pixel work becomes three adds and three clamps. Built once per profile.
pub(super) struct YuvTables {
    /// The luma term, in 16.16: `(y - 16) * 255/219` for a studio-swing profile, `y` for a
    /// full-range one.
    pub(super) luma: [i32; 256],
    pub(super) cr_r: [i32; 256],
    pub(super) cr_g: [i32; 256],
    pub(super) cb_g: [i32; 256],
    pub(super) cb_b: [i32; 256],
}

/// The four `SceGxmYuvProfile`s, in 16.16, indexed by the enum: `(luma offset, luma scale,
/// Cr->R, Cb->G, Cr->G, Cb->B)`. The standard BT.601 / BT.709 matrices over studio-swing
/// ranges (luma 16..235, chroma 16..240) or full range (0..255).
///
/// - 0 `BT601_STANDARD`: Y' x 1.164383, Cr x 1.596027, Cb x -0.391762, Cr x -0.812968, Cb x 2.017232
/// - 1 `BT709_STANDARD`: Y' x 1.164383, Cr x 1.792741, Cb x -0.213249, Cr x -0.532909, Cb x 2.112402
/// - 2 `BT601_FULL_RANGE`: Y, Cr x 1.402, Cb x -0.344136, Cr x -0.714136, Cb x 1.772
/// - 3 `BT709_FULL_RANGE`: Y, Cr x 1.5748, Cb x -0.187324, Cr x -0.468124, Cb x 1.8556
///
/// The GPU path (`texenc.wgsl`, `yuv_to_rgb`) carries the same numbers; a test holds them equal.
pub const YUV_PROFILES: [(i32, i32, i32, i32, i32, i32); 4] = [
    (16, 76309, 104597, -25675, -53279, 132201),
    (16, 76309, 117489, -13975, -34925, 138438),
    (0, 65536, 91881, -22554, -46802, 116130),
    (0, 65536, 103206, -12276, -30679, 121609),
];

pub(super) static YUV_TABLES: std::sync::LazyLock<[YuvTables; 4]> = std::sync::LazyLock::new(|| {
    YUV_PROFILES.map(|(off, scale, cr_r, cb_g, cr_g, cb_b)| {
        let mut t = YuvTables { luma: [0; 256], cr_r: [0; 256], cr_g: [0; 256], cb_g: [0; 256], cb_b: [0; 256] };
        for i in 0..256usize {
            t.luma[i] = (i as i32 - off) * scale;
            let c = i as i32 - 128;
            t.cr_r[i] = cr_r * c;
            t.cr_g[i] = cr_g * c;
            t.cb_g[i] = cb_g * c;
            t.cb_b[i] = cb_b * c;
        }
        t
    })
});

/// Round a 16.16 fixed-point channel to a byte.
pub(super) fn clamp8(v: i32) -> u8 {
    ((v + 32768) >> 16).clamp(0, 255) as u8
}

/// YUV to full-range RGB under `SceGxmYuvProfile` `profile` ([`YUV_PROFILES`]). Integer
/// arithmetic in 16.16, which is exact enough that no channel differs from the float form by
/// more than one step.
///
/// The bulk path uses [`YUV_TABLES`]; this is the same arithmetic written out, and the test
/// below holds the two together.
// Kept: the written-out arithmetic the table path is checked against.
#[allow(dead_code)]
pub(super) fn yuv_to_rgb(profile: usize, y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let (off, scale, cr_r, cb_g, cr_g, cb_b) = YUV_PROFILES[profile];
    let y = (y as i32 - off) * scale;
    let u = cb as i32 - 128;
    let v = cr as i32 - 128;
    let clamp = |v: i32| ((v + 32768) >> 16).clamp(0, 255) as u8;
    [clamp(y + cr_r * v), clamp(y + cb_g * u + cr_g * v), clamp(y + cb_b * u)]
}


/// Say, once per (slot, channel order, profile), which conversion a YUV texture is decoded with.
///
/// `sceGxmSetYuvProfile` picks between BT.601 and BT.709 and between studio and full range,
/// per context and per slot, so nothing about the texture records which applies. Converting
/// with the wrong one comes out washed-out or over-saturated and looks like a decoder fault.
pub(super) fn report_yuv_profile(base_format: u32, swizzle: u32, profile: usize) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<(u32, u32, usize)>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g
        .get_or_insert_with(HashSet::new)
        .insert((base_format, (swizzle >> 12) & 0x7, profile))
    {
        return;
    }
    // The packed form names its slot in bit 14 and its byte order in the low two bits;
    // the planar forms name the slot in bit 13 and swap chroma in bit 12.
    let (csc, order) = if base_format == YUV422 {
        (
            if (swizzle >> 14) & 1 == 0 { "CSC0" } else { "CSC1" },
            ["YUYV", "YVYU", "UYVY", "VYUY"][((swizzle >> 12) & 0x3) as usize],
        )
    } else {
        (
            if (swizzle >> 13) & 1 == 0 { "CSC0" } else { "CSC1" },
            if (swizzle >> 12) & 1 == 0 { "YUV" } else { "YVU" },
        )
    };
    let name = ["BT601_STANDARD", "BT709_STANDARD", "BT601_FULL_RANGE", "BT709_FULL_RANGE"][profile];
    tracing::info!(
        target: "vitars::render",
        "gxm yuv: a {order} texture on slot {csc} is converted with {name} (the \
         profile the context has set for that slot; BT601_STANDARD until sceGxmSetYuvProfile)"
    );
}

/// Decode an F16F16F16F16 texture onto the HALF seam, lane for lane.
///
/// A straight copy of the guest's own halves through the channel swizzle - bit-exact, which is
/// the whole reason for the wider seam; every other wide
/// format decodes through the shared unclamped decoder,
/// signed BC blocks through the block decoder.
pub(super) fn decode_texture_rgba16f(
    t: &BoundTexture,
    work: &mut BuildWork,
) -> (u32, u32, Vec<u8>, TexelSeam) {
    let faces = t.faces.max(1);
    let texels = (t.width * t.height * faces) as usize;
    let mut out = vec![0u8; texels * 8];
    // The channel swizzle field, bits 12..14 of the full `SceGxmTextureFormat` - the same
    // extraction `decode_uncompressed_at` does. Passing `t.swizzle` raw permutes by whatever the
    // whole word happens to be, which is a plausible-looking wrong picture rather than an error.
    let swizzle = (t.swizzle >> 12) & 0x7;
    for f in 0..faces {
        let face_len = (t.width * t.height * 8) as u64;
        DECODE_BY_FORMAT.lock().unwrap()[(t.base_format & 0xff) as usize] += face_len;
        work.tex_out_per_texel += face_len;
        // Signed BC blocks decode a block at a time, addressed as
        // `decode_face_fast` addresses them; a block texel has no
        // per-texel guest bytes for the shared decoder below.
        if matches!(t.base_format, 0x89 | 0x8b) {
            let block_bytes = if t.base_format == 0x89 { 8usize } else { 16 };
            let face_base = (f * t.face_bytes) as usize;
            let swizzled = swizzled_type(t.tex_type);
            let (pw, ph) = if swizzled {
                (
                    t.width.div_ceil(4).next_power_of_two(),
                    t.height.div_ceil(4).next_power_of_two(),
                )
            } else {
                (0, 0)
            };
            for by in 0..t.height.div_ceil(4) {
                for bx in 0..t.width.div_ceil(4) {
                    let block_index = if swizzled {
                        morton_index(bx, by, pw, ph)
                    } else {
                        by * (t.stride / block_bytes as u32) + bx
                    };
                    let off = face_base + (block_index as usize) * block_bytes;
                    let block = t.pixels.get(off..off + block_bytes).unwrap_or(&[]);
                    let texels = decode_bc_block_signed(block, t.base_format);
                    for py in 0..4.min(t.height - by * 4) {
                        for px in 0..4.min(t.width - bx * 4) {
                            let c = texels[(py * 4 + px) as usize];
                            let lanes = bc_swizzle_f32(t.base_format, c, swizzle)
                                .map(vitars_platform::gpu::f32_to_half);
                            let o = ((f * t.height + by * 4 + py) * t.width + bx * 4 + px)
                                as usize
                                * 8;
                            for (i, l) in lanes.iter().enumerate() {
                                out[o + i * 2..o + i * 2 + 2]
                                    .copy_from_slice(&l.to_le_bytes());
                            }
                        }
                    }
                }
            }
            continue;
        }
        let mut o = (f * t.width * t.height * 8) as usize;
        for y in 0..t.height {
            for x in 0..t.width {
                // The lane offsets are the byte-seam decoder's, so the two paths agree about
                // WHICH lane is which; only the width of what is kept differs.
                let base = texel_byte_offset(t, f, x, y);
                let lanes: [u16; 4] = if t.base_format == 0x1b {
                    // F16F16F16F16 carries its halves whole.
                    let raw = |i: usize| -> u16 {
                        let b = |k: usize| t.pixels.get(base + k).copied().unwrap_or(0);
                        u16::from_le_bytes([b(i * 2), b(i * 2 + 1)])
                    };
                    swizzle4_u16(raw(0), raw(1), raw(2), raw(3), swizzle)
                } else {
                    // Every other wide format through the
                    // shared decoder, unclamped, at the
                    // guest texel's own width.
                    let guest: Vec<u8> = (0..8)
                        .map(|k| t.pixels.get(base + k).copied().unwrap_or(0))
                        .collect();
                    vitars_platform::gpu::decode_wide_texel(t.base_format, swizzle, &guest)
                        .unwrap_or([0.0; 4])
                        .map(vitars_platform::gpu::f32_to_half)
                };
                for (i, l) in lanes.iter().enumerate() {
                    out[o + i * 2..o + i * 2 + 2].copy_from_slice(&l.to_le_bytes());
                }
                o += 8;
            }
        }
    }
    (t.width, t.height, out, TexelSeam::Rgba16Float)
}

/// Decode an F32F32 texture onto the 32-bit float seam, word for word - see [`seam_for_format`].
/// The texel's two words land in (r, g) as stored: the hardware hands a 64-bit raw-lane texel to
/// the shader unconverted, and the sampled view reads (r, g, 0, 1).
pub(super) fn decode_texture_rg32f(t: &BoundTexture, work: &mut BuildWork) -> (u32, u32, Vec<u8>, TexelSeam) {
    let faces = t.faces.max(1);
    let texels = (t.width * t.height * faces) as usize;
    let mut out = vec![0u8; texels * 8];
    for f in 0..faces {
        let face_len = (t.width * t.height * 8) as u64;
        DECODE_BY_FORMAT.lock().unwrap()[(t.base_format & 0xff) as usize] += face_len;
        work.tex_out_per_texel += face_len;
        let mut o = (f * t.width * t.height * 8) as usize;
        for y in 0..t.height {
            for x in 0..t.width {
                let base = texel_byte_offset(t, f, x, y);
                for k in 0..8 {
                    out[o + k] = t.pixels.get(base + k).copied().unwrap_or(0);
                }
                o += 8;
            }
        }
    }
    (t.width, t.height, out, TexelSeam::Rg32Float)
}

/// A texture whose texel is ONE channel, and how that channel reduces to the shared RGBA8
/// seam. Resolved once per face by [`SingleChannel::of`].
///
/// THE FORMAT IS A CONSTANT OF THE FACE AND WAS BEING RE-DECIDED PER TEXEL.
///
/// `decode_uncompressed_at` opens with a fifteen-arm `match t.base_format` and re-reads the
/// swizzle field, and the fast walk called it once per texel - so a 1024x1024 face ran that
/// dispatch a million times to reach the same arm every time. Single-channel formats are the
/// bulk of what a real title decodes here: MEASURED on a retail golf title, the 16-bit
/// single-channel family alone is **151.9 MB of the run's 270.5 MB**, with 8-bit single
/// channel (font atlases and coverage masks) another 10.1 MB.
///
/// Only families whose lane is a pure function of its own bytes are listed. Anything else
/// falls back to the general per-texel decode, unchanged.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SingleChannel {
    /// U8 / S8 - the byte IS the lane.
    Bits8,
    /// U16, reduced by [`unorm16_to_u8`].
    Unorm16,
    /// S16, reduced by [`snorm16_to_u8`].
    Snorm16,
    /// F16, which is not a fixed-point range and keeps the float reduction.
    Half16,
}

impl SingleChannel {
    pub(super) fn of(base_format: u32) -> Option<SingleChannel> {
        match base_format {
            0x00 | 0x01 => Some(SingleChannel::Bits8),
            0x09 => Some(SingleChannel::Unorm16),
            0x0a => Some(SingleChannel::Snorm16),
            0x0b => Some(SingleChannel::Half16),
            _ => None,
        }
    }

    /// The lane at `off`, reading zeros past the end of the buffer exactly as
    /// `decode_uncompressed_at`'s bounds-checked `byte` helper does.
    #[inline]
    pub(super) fn lane(self, px: &[u8], off: usize) -> u8 {
        let byte = |i: usize| -> u8 { px.get(off + i).copied().unwrap_or(0) };
        match self {
            SingleChannel::Bits8 => byte(0),
            SingleChannel::Unorm16 => unorm16_to_u8(u16::from_le_bytes([byte(0), byte(1)])),
            SingleChannel::Snorm16 => snorm16_to_u8(u16::from_le_bytes([byte(0), byte(1)])),
            SingleChannel::Half16 => {
                let v = half_to_f32(u16::from_le_bytes([byte(0), byte(1)]));
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            }
        }
    }
}

/// Decode one face of a BLOCK-COMPRESSED texture a block at a time, into `out`. Returns
/// false for anything this path does not cover, leaving the caller on the per-texel path.
///
/// # Why this exists
/// [`texel_rgba_face`] answers for ONE texel, and for a block-compressed format answering
/// for one texel means decoding the whole 4x4 block it belongs to - so the plain loop
/// decodes every block SIXTEEN TIMES, and recomputes that block's Morton address and
/// re-dispatches on the format sixteen times with it. That is invisible until a title
/// streams: MEASURED in the browser mid-race, a single frame that first sees a new stretch
/// of track decoded 263 textures / 45.6 MB and spent **2,498 ms** inside `build`, while a
/// frame of 444 draws that decoded nothing built in **1.2 ms**. Build time tracked decoded
/// megabytes and nothing else.
///
/// This walks blocks instead: one decode, one address, one dispatch, sixteen texels
/// written. It is the same arithmetic per texel, so the output is byte-for-byte what the
/// per-texel path produces - `blockwise_decode_matches_per_texel` is the test that says so,
/// and the per-texel function stays as the oracle it checks against.
pub(super) fn decode_face_fast(t: &BoundTexture, face: u32, out: &mut [u8]) -> bool {
    let Some((block_w, block_h, block_bytes)) = block_layout(t.base_format) else {
        return false;
    };
    // PVRTC is not block-LOCAL (a texel reads the four blocks whose centres surround it), so
    // it cannot go through the block walker below - it has a whole-IMAGE decode of its own,
    // which is the same arithmetic with the block decodes and their addressing hoisted out of
    // the texel loop. It is the largest decoded family measured (47%) and the one WebGPU
    // cannot be handed compressed, so this path is not optional. The channel swizzle is not
    // applied here, exactly as `texel_rgba_face` does not apply it to PVRTC.
    if let Some(variant) = crate::pvrtc::Variant::from_base_format(t.base_format) {
        if !pvrtc_whole_image() {
            return false;
        }
        let face_base = (face * t.face_bytes) as usize;
        let face_bytes = t.pixels.get(face_base..).unwrap_or(&[]);
        crate::pvrtc::decode_face(
            face_bytes,
            t.width,
            t.height,
            variant,
            swizzled_type(t.tex_type),
            out,
        );
        return true;
    }
    // UNCOMPRESSED: one texel per "block". Same hoist, different inner step - the per-texel
    // path re-derives the block layout, the PVRTC test, the swizzle mode and the two
    // power-of-two paddings for EVERY texel, and MEASURED on a mid-race desktop frame this
    // family is 2.11 MB of the 3.83 MB decoded, i.e. the larger half.
    if block_w == 1 && block_h == 1 {
        let face_base = (face * t.face_bytes) as usize;
        // Both constants of the FACE - see `SingleChannel`, and `decode_uncompressed_at` for
        // the fifteen-arm dispatch this is hoisting out of the texel loop.
        let single = SingleChannel::of(t.base_format);
        let swz = (t.swizzle >> 12) & 0x7;
        if swizzled_type(t.tex_type) {
            // The interleave once per row and once per column instead of once per texel - see
            // `morton_tables`, which is asserted to be the same function as `morton_index`.
            let (pw, ph) = (t.width.next_power_of_two(), t.height.next_power_of_two());
            let (xs, ys) = morton_tables(pw, ph, t.width, t.height);
            // The same identity as the linear branch below: a swizzled `U8U8U8U8` in swizzle 0
            // still decodes to its own four bytes, so only the ADDRESSING is Morton. Worth
            // splitting because this is the other half of the paletted working set.
            let identity32 =
                block_bytes == 4 && t.base_format == U8U8U8U8 && ((t.swizzle >> 12) & 0x7) == 0;
            let mut o = 0usize;
            for y in 0..t.height {
                let yb = ys[y as usize];
                for x in 0..t.width {
                    let off = face_base + ((xs[x as usize] + yb) * block_bytes) as usize;
                    match (identity32, t.pixels.get(off..off + 4)) {
                        (true, Some(src)) => out[o..o + 4].copy_from_slice(src),
                        _ => match single {
                            Some(k) => out[o..o + 4]
                                .copy_from_slice(&swizzle1(k.lane(&t.pixels, off), swz)),
                            None => out[o..o + 4].copy_from_slice(&decode_uncompressed_at(t, off)),
                        },
                    }
                    o += 4;
                }
            }
        } else {
            // A LINEAR U8U8U8U8 IN THE IDENTITY SWIZZLE IS A ROW COPY.
            // SWIZZLE4 selector 0 (ABGR) is the identity permutation, so
            // `decode_uncompressed_at` returns the four memory bytes unchanged - the row is
            // already the RGBA8 this function is producing. This is the shape a PALETTED
            // texture arrives in after `expand_paletted_texture` (which writes `U8U8U8U8` and
            // keeps the guest's swizzle), and that is the golf title's whole texture working
            // set: 608 MB of the run's 618 MB of decode. Walking it per texel through a format
            // match was 15% of the browser worker on top of the addressing above.
            //
            // ONLY `U8U8U8U8`, deliberately. `0x0c..=0x1a` is the arm that catches the 32-bit
            // four-channel family, but it is a FALLTHROUGH: `0x0e`, `0x0f..=0x11`, `0x12/0x13`,
            // `0x15`, `0x17/0x18` are all inside that range and are decoded by their own arms
            // above it. Taking the range at face value made `0x0e` (U2U10U10U10) copy its raw
            // bytes, which `uncompressed_fast_path_matches_per_texel` caught immediately.
            let identity32 =
                block_bytes == 4 && t.base_format == U8U8U8U8 && ((t.swizzle >> 12) & 0x7) == 0;
            let mut o = 0usize;
            for y in 0..t.height {
                let row = face_base + (y * t.stride) as usize;
                let n = (t.width * 4) as usize;
                if identity32 {
                    match t.pixels.get(row..row + n) {
                        Some(src) => out[o..o + n].copy_from_slice(src),
                        // Short source: fall back to the per-texel walk for THIS row, which
                        // zero-fills past the end exactly as it always did.
                        None => {
                            for x in 0..t.width {
                                let off = row + (x * block_bytes) as usize;
                                out[o + (x * 4) as usize..o + (x * 4) as usize + 4]
                                    .copy_from_slice(&decode_uncompressed_at(t, off));
                            }
                        }
                    }
                    o += n;
                    continue;
                }
                // The single-channel walk is split out rather than branched inside the
                // loop so the reduction and the SWIZZLE1 routing are each decided once for
                // the whole row instead of once per texel.
                if let Some(k) = single {
                    for x in 0..t.width {
                        let off = row + (x * block_bytes) as usize;
                        out[o..o + 4].copy_from_slice(&swizzle1(k.lane(&t.pixels, off), swz));
                        o += 4;
                    }
                    continue;
                }
                for x in 0..t.width {
                    let off = row + (x * block_bytes) as usize;
                    out[o..o + 4].copy_from_slice(&decode_uncompressed_at(t, off));
                    o += 4;
                }
            }
        }
        return true;
    }
    if block_w <= 1 {
        return false;
    }
    let face_base = (face * t.face_bytes) as usize;
    let swizzle = (t.swizzle >> 12) & 0x7;
    let swizzled = swizzled_type(t.tex_type);
    let (pw, ph) = if swizzled {
        (
            t.width.div_ceil(block_w).next_power_of_two(),
            t.height.div_ceil(block_h).next_power_of_two(),
        )
    } else {
        (0, 0)
    };
    let blocks_x = t.width.div_ceil(block_w);
    let blocks_y = t.height.div_ceil(block_h);
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let block_index = if swizzled {
                morton_index(bx, by, pw, ph)
            } else {
                by * (t.stride / block_bytes) + bx
            };
            let off = face_base + (block_index * block_bytes) as usize;
            let block = t.pixels.get(off..off + block_bytes as usize).unwrap_or(&[]);
            // ONE palette per block - see `decode_bc_block`.
            let texels = decode_bc_block(block, t.base_format);
            // The trailing blocks of a non-multiple-of-4 texture are partly outside the
            // image; only the texels inside it are written, exactly as the per-texel loop
            // (which never asks for the others) would.
            for py in 0..block_h.min(t.height - by * block_h) {
                let y = by * block_h + py;
                for px in 0..block_w.min(t.width - bx * block_w) {
                    let x = bx * block_w + px;
                    let c = texels[(py * 4 + px) as usize];
                    let o = ((y * t.width + x) * 4) as usize;
                    out[o..o + 4].copy_from_slice(&bc_swizzle(t.base_format, c, swizzle));
                }
            }
        }
    }
    true
}

/// Decode the single texel at integer coordinates `(x, y)` (already wrapped/clamped
/// into `[0, width) x [0, height)`) to straight RGBA8. Handles the block-compressed
/// (BC/DXT, optionally Morton-swizzled) and the uncompressed format families; an
/// unknown format returns opaque magenta so it is visible, not silent.
pub(super) fn texel_rgba(t: &BoundTexture, x: u32, y: u32) -> [u8; 4] {
    texel_rgba_face(t, 0, x, y)
}

/// [`texel_rgba`] for a chosen `face` of a cube map (face 0 for an ordinary texture). Faces
/// are stored back to back, each laid out exactly like a standalone texture of the same size,
/// so a face is just a byte offset applied to every fetch.
pub(super) fn texel_rgba_face(t: &BoundTexture, face: u32, x: u32, y: u32) -> [u8; 4] {
    let Some((block_w, block_h, block_bytes)) = block_layout(t.base_format) else {
        report_undecodable_texture_format(t.base_format, t.tex_type);
        return [255, 0, 255, 255];
    };
    let face_base = (face * t.face_bytes) as usize;
    // PVRTC is block-based but NOT block-local: a texel needs the four blocks whose centres
    // surround it, so it cannot go through the single-block path below.
    if let Some(variant) = crate::pvrtc::Variant::from_base_format(t.base_format) {
        let face = t.pixels.get(face_base..).unwrap_or(&[]);
        return crate::pvrtc::texel(
            face,
            t.width,
            t.height,
            x,
            y,
            variant,
            swizzled_type(t.tex_type),
        );
    }
    // Block-compressed (BC/DXT): locate the 4x4 block (Morton-addressed when the
    // texture is swizzled, else row-major), decode it, and apply the channel
    // swizzle to the decoded RGBA (ABGR/field 0 is the identity).
    if block_w > 1 {
        let (bx, by) = (x / block_w, y / block_h);
        let block_index = if swizzled_type(t.tex_type) {
            let pw = t.width.div_ceil(block_w).next_power_of_two();
            let ph = t.height.div_ceil(block_h).next_power_of_two();
            morton_index(bx, by, pw, ph)
        } else {
            by * (t.stride / block_bytes) + bx
        };
        let off = face_base + (block_index * block_bytes) as usize;
        let block = t.pixels.get(off..off + block_bytes as usize).unwrap_or(&[]);
        let rgba = decode_bc_texel(block, t.base_format, x % block_w, y % block_h);
        let swizzle = (t.swizzle >> 12) & 0x7;
        return bc_swizzle(t.base_format, rgba, swizzle);
    }
    // Uncompressed. A SWIZZLED texture is Morton-addressed over a power-of-two-padded grid
    // exactly like the block-compressed case above - the only difference is that the "block"
    // is one texel, so the interleave runs over texel coordinates directly. Reading one
    // row-major instead scrambles it into blocky noise that still carries the right COLOURS,
    // which is what made this look like intentional "data readout" art rather than a bug: a
    // retail title's small cyan-on-black UI panels came out as static while every other
    // texture on the same screen was fine, because the others were LINEAR (type 3), solid
    // 8x8 fills (where a permutation is invisible), or block-compressed (already handled).
    let off = if swizzled_type(t.tex_type) {
        let pw = t.width.next_power_of_two();
        let ph = t.height.next_power_of_two();
        face_base + (morton_index(x, y, pw, ph) * block_bytes) as usize
    } else {
        face_base + (y * t.stride + x * block_bytes) as usize
    };
    decode_uncompressed_at(t, off)
}

/// Decode ONE uncompressed texel, given the byte offset its lanes start at.
///
/// Split out of [`texel_rgba_face`] so a whole-face decode can compute that offset in a
/// tight loop instead of re-deriving the block layout, the PVRTC test, the swizzle mode and
/// the power-of-two padding for every texel. The arithmetic below is unchanged, so the two
/// callers cannot disagree.
pub(super) fn decode_uncompressed_at(t: &BoundTexture, off: usize) -> [u8; 4] {
    let px = &t.pixels;
    let byte = |i: usize| -> u8 { *px.get(off + i).unwrap_or(&0) };
    // Channel swizzle field (bits 12..14 of the full SceGxmTextureFormat).
    let swizzle = (t.swizzle >> 12) & 0x7;
    match t.base_format {
        // 24-bit three-channel (U8U8U8): opaque. SWIZZLE3 BGR(0)/RGB(1); the 24-bit
        // value's MSB is memory byte b2, so RGB(1) -> [b2,b1,b0], BGR(0) -> [b0,b1,b2].
        0x98 | 0x99 => {
            let (b0, b1, b2) = (byte(0), byte(1), byte(2));
            match swizzle {
                1 => [b2, b1, b0, 255], // RGB
                _ => [b0, b1, b2, 255], // BGR
            }
        }
        // Two-channel 16-bit lanes (U16U16 / S16S16 / F16F16), 32 bits total. These sit
        // inside the byte-wise 8888 range below but are NOT four 8-bit lanes: decoding them
        // as bytes splits each 16-bit value in half and produces noise, so they are pulled
        // out ahead of it. SWIZZLE2, low lane first.
        0x0f..=0x11 => {
            let lane = |i: usize| -> u8 {
                let raw = u16::from_le_bytes([byte(i * 2), byte(i * 2 + 1)]);
                let v = match t.base_format {
                    0x0f => raw as f32 / 65535.0,
                    0x10 => ((raw as i16) as f32 / 32767.0).max(0.0),
                    _ => half_to_f32(raw),
                };
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            swizzle2(lane(0), lane(1), swizzle)
        }
        // Single-channel 32-bit (F32 / F32M / U32 / S32). One value, routed by SWIZZLE1.
        // F32M is F32 with the sign bit used as a flag; the magnitude is what a colour
        // read wants, so it decodes as the absolute value.
        0x12 | 0x13 | 0x17 | 0x18 => {
            let raw = u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]);
            let v = match t.base_format {
                0x12 => f32::from_bits(raw),
                0x13 => f32::from_bits(raw).abs(),
                0x17 => raw as f32 / u32::MAX as f32,
                _ => ((raw as i32) as f32 / i32::MAX as f32).max(0.0),
            };
            swizzle1((v.clamp(0.0, 1.0) * 255.0).round() as u8, swizzle)
        }
        // X8U24: an 8-bit stencil byte over a 24-bit unsigned depth. SWIZZLE2 names the two
        // (SD / DS); the depth is the value a colour read means, normalized over 24 bits.
        0x15 => {
            let raw = u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]);
            let d = ((raw & 0x00ff_ffff) as f32 / 16_777_215.0 * 255.0).round() as u8;
            let s = (raw >> 24) as u8;
            match swizzle {
                1 => [d, s, 0, 255], // DS
                _ => [s, d, 0, 255], // SD
            }
        }
        // U2U10U10U10: three 10-bit lanes under a 2-bit alpha, permuted by SWIZZLE4 with the
        // 2-bit lane in the alpha role (as U1U5U5U5 does with its 1-bit lane).
        0x0e => {
            let w = u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]);
            let ten = |sh: u32| ((((w >> sh) & 0x3ff) as f32 / 1023.0) * 255.0).round() as u8;
            let a = (((w >> 30) & 0x3) as f32 / 3.0 * 255.0).round() as u8;
            match swizzle {
                1 => [ten(20), ten(10), ten(0), a], // ARGB
                _ => [ten(0), ten(10), ten(20), a], // ABGR
            }
        }
        // U2F10F10F10: three unsigned packed 10-bit FLOATS under a 2-bit unorm alpha - the
        // float sibling of U2U10U10U10 above, and it shares that format's lane order (the
        // 2-bit lane at the top, in the alpha role, so SWIZZLE4 applies unchanged). Each
        // 10-bit lane is 5 bits of exponent over 5 of mantissa, bias 15, no sign - the same
        // encoding as F11F11F10's third lane.
        //
        // Without this arm every draw sampling one was painted MAGENTA, which is what a golf
        // title's club shaft was.
        0x9a => {
            let w = u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]);
            let ten = |sh: u32| -> u8 {
                let bits = (w >> sh) & 0x3ff;
                let (exp, mant) = (bits >> 5, bits & 0x1f);
                let v = if exp == 0 {
                    // Denormal: no implicit leading one.
                    mant as f32 / 32.0 * 2f32.powi(-14)
                } else {
                    (1.0 + mant as f32 / 32.0) * 2f32.powi(exp as i32 - 15)
                };
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            let a = (((w >> 30) & 0x3) as f32 / 3.0 * 255.0).round() as u8;
            match swizzle {
                1 => [ten(20), ten(10), ten(0), a], // ARGB
                _ => [ten(0), ten(10), ten(20), a], // ABGR
            }
        }
        // F11F11F10: three unsigned packed floats (no sign bit) - 11/11/10 bits from the
        // low end, exponent bias 15, exactly the half-float layout minus the sign and with
        // a shorter mantissa. SWIZZLE3 BGR/RGB.
        0x1a => {
            let w = u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]);
            let small = |bits: u32, mant_bits: u32| -> f32 {
                let exp = bits >> mant_bits;
                let mant = bits & ((1 << mant_bits) - 1);
                let scale = (1u32 << mant_bits) as f32;
                if exp == 0 {
                    // Denormal: no implicit leading one.
                    mant as f32 / scale * 2f32.powi(-14)
                } else {
                    (1.0 + mant as f32 / scale) * 2f32.powi(exp as i32 - 15)
                }
            };
            let c0 = small(w & 0x7ff, 6);
            let c1 = small((w >> 11) & 0x7ff, 6);
            let c2 = small((w >> 22) & 0x3ff, 5);
            let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            match swizzle {
                1 => [q(c2), q(c1), q(c0), 255], // RGB
                _ => [q(c0), q(c1), q(c2), 255], // BGR
            }
        }
        // SE5M9M9M9: three 9-bit mantissas sharing one 5-bit exponent (bias 15, no implicit
        // leading one - the RGB9E5 layout). SWIZZLE3 BGR/RGB.
        0x19 => {
            let w = u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]);
            let scale = 2f32.powi((w >> 27) as i32 - 15 - 9);
            let m = |sh: u32| (((w >> sh) & 0x1ff) as f32 * scale).clamp(0.0, 1.0);
            let q = |v: f32| (v * 255.0).round() as u8;
            match swizzle {
                1 => [q(m(18)), q(m(9)), q(m(0)), 255], // RGB
                _ => [q(m(0)), q(m(9)), q(m(18)), 255], // BGR
            }
        }
        // 32-bit four-channel (U8U8U8U8 et al). SWIZZLE4 permutes the memory bytes.
        0x0c..=0x1a => swizzle4(byte(0), byte(1), byte(2), byte(3), swizzle),
        // U8U3U3U2: one 16-bit word, lanes MSB->LSB 8 / 3 / 3 / 2, so the same SWIZZLE4
        // selector applies with the 8-bit lane in the b3 role.
        0x03 => {
            let w = u16::from_le_bytes([byte(0), byte(1)]);
            let b3 = (w >> 8) as u8;
            let b2 = ((((w >> 5) & 0x7) as u32 * 255) / 7) as u8;
            let b1 = ((((w >> 2) & 0x7) as u32 * 255) / 7) as u8;
            let b0 = (((w & 0x3) as u32 * 255) / 3) as u8;
            swizzle4(b0, b1, b2, b3, swizzle)
        }
        // S5S5U6: opaque 16-bit three-channel, lanes MSB->LSB 5 / 5 / 6 with the two 5-bit
        // lanes SIGNED. SWIZZLE3 names them BGR(0)/RGB(1) as U5U6U5 does.
        0x06 => {
            let w = u16::from_le_bytes([byte(0), byte(1)]);
            let s5 = |v: u32| -> u8 {
                // Sign-extend a 5-bit two's-complement lane, then map [-1,1] -> [0,255].
                let s = if v & 0x10 != 0 {
                    v as i32 - 32
                } else {
                    v as i32
                };
                (((s as f32 / 15.0).clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8
            };
            let hi = s5((w >> 11) as u32 & 0x1f);
            let mid = s5((w >> 6) as u32 & 0x1f);
            let lo = (((w & 0x3f) as u32 * 255) / 63) as u8;
            match swizzle {
                1 => [hi, mid, lo, 255], // RGB
                _ => [lo, mid, hi, 255], // BGR
            }
        }
        // Two-channel 8-bit (U8U8 / S8S8): SWIZZLE2 over (low byte, high byte).
        0x07 | 0x08 => {
            let lane = |b: u8| -> u8 {
                if t.base_format == 0x08 {
                    (((b as i8) as f32 / 127.0).max(0.0) * 255.0).round() as u8
                } else {
                    b
                }
            };
            swizzle2(lane(byte(0)), lane(byte(1)), swizzle)
        }
        // Single-channel 16-bit (U16 / S16 / F16), reduced to 8 bits for the shared RGBA8
        // seam and routed by SWIZZLE1 exactly as the 8-bit single-channel case below.
        0x09..=0x0b => {
            let raw = u16::from_le_bytes([byte(0), byte(1)]);
            let lane = match t.base_format {
                0x09 => unorm16_to_u8(raw),
                0x0a => snorm16_to_u8(raw),
                // F16 is not a fixed-point range, so it keeps the float reduction. It is also
                // not the family this costs anything on - see `unorm16_to_u8`.
                _ => (half_to_f32(raw).clamp(0.0, 1.0) * 255.0).round() as u8,
            };
            swizzle1(lane, swizzle)
        }
        // Two-channel 32-bit lanes (F32F32 / U32U32), 64 bits total. SWIZZLE2.
        0x1e | 0x1f => {
            let lane = |i: usize| -> u8 {
                let raw = u32::from_le_bytes([
                    byte(i * 4),
                    byte(i * 4 + 1),
                    byte(i * 4 + 2),
                    byte(i * 4 + 3),
                ]);
                let v = match t.base_format {
                    0x1e => f32::from_bits(raw),
                    _ => raw as f32 / u32::MAX as f32,
                };
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            swizzle2(lane(0), lane(1), swizzle)
        }
        // U1U5U5U5: little-endian 16-bit, MSB->LSB lanes = [1-bit A, 5, 5, 5]. The
        // 1-bit lane is the alpha; the three 5-bit lanes permute by swizzle.
        0x04 => {
            let w = u16::from_le_bytes([byte(0), byte(1)]);
            let a = if w & 0x8000 != 0 { 255 } else { 0 };
            let hi = (((w >> 10) & 0x1f) as u32 * 255 / 31) as u8; // bits 14..10
            let mid = (((w >> 5) & 0x1f) as u32 * 255 / 31) as u8; // bits 9..5
            let lo = ((w & 0x1f) as u32 * 255 / 31) as u8; // bits 4..0
            match swizzle {
                1 => [hi, mid, lo, a], // ARGB: R,G,B = hi,mid,lo
                _ => [lo, mid, hi, a], // ABGR: R,G,B = lo,mid,hi
            }
        }
        // U5U6U5: opaque 5-6-5 (SWIZZLE3 BGR/RGB); high 5 bits are R for RGB order.
        0x05 => {
            let w = u16::from_le_bytes([byte(0), byte(1)]);
            let hi = (((w >> 11) & 0x1f) as u32 * 255 / 31) as u8;
            let g = (((w >> 5) & 0x3f) as u32 * 255 / 63) as u8;
            let lo = ((w & 0x1f) as u32 * 255 / 31) as u8;
            match swizzle {
                0 => [lo, g, hi, 255], // BGR
                _ => [hi, g, lo, 255], // RGB
            }
        }
        // U4U4U4U4: MSB->LSB nibble lanes permute by swizzle (as for 8888).
        0x02 => {
            let w = u16::from_le_bytes([byte(0), byte(1)]);
            let n = |sh: u32| (((w >> sh) & 0xf) as u32 * 255 / 15) as u8;
            // n0 = LSB nibble .. n3 = MSB nibble, matching b0..b3 lane roles.
            swizzle4(n(0), n(4), n(8), n(12), swizzle)
        }
        // 64-bit four-channel. The four lanes sit in memory order exactly as the 8888 case's
        // four bytes do, so the same SWIZZLE4 selector permutes them. Each lane is reduced to
        // 8 bits for the shared RGBA8 texture seam: F16 saturates to [0,1] (these are HDR
        // lookup tables - a value above 1.0 clamps, which the seam cannot represent), while
        // U16/S16 are normalized ranges that map exactly.
        0x1b..=0x1d => {
            let lane = |i: usize| -> u8 {
                let raw = u16::from_le_bytes([byte(i * 2), byte(i * 2 + 1)]);
                match t.base_format {
                    0x1b => (half_to_f32(raw).clamp(0.0, 1.0) * 255.0).round() as u8,
                    0x1c => unorm16_to_u8(raw),
                    _ => snorm16_to_u8(raw),
                }
            };
            swizzle4(lane(0), lane(1), lane(2), lane(3), swizzle)
        }
        // Single channel U8/S8 (fonts, coverage masks): route the one channel to RGBA
        // per the format's SWIZZLE1 selector. Font atlases are typically RRRR (coverage
        // in every channel, so alpha carries it) or 000R/111R (coverage in alpha);
        // forcing alpha to 255 would turn the transparent inter-glyph gaps into opaque
        // boxes that overwrite neighbouring glyphs.
        0x00 | 0x01 => swizzle1(byte(0), swizzle),
        // Unknown format: opaque magenta, and it says so. Magenta on screen is only useful
        // if it can be traced back to a format number, and a texel decoder is far too hot to
        // report per call - so the report is deduped by format and printed once.
        _ => {
            report_undecodable_texture_format(t.base_format, t.tex_type);
            [255, 0, 255, 255]
        }
    }
}

/// Report - once per distinct base format, unconditionally - that a texture's format has no
/// texel decode, so every draw sampling it is painted magenta.
///
/// The counterpart of the capture side's unsized-format report: that one covers a format
/// whose SIZE is unknown (the unit ends up unbound), this one a format that is sized but not
/// decodable (the unit binds a magenta image). Both are silent failures otherwise, and they
/// look nothing alike on screen.
/// Say that a bound texture has NO EXTENT, so everything sampling it is painted magenta.
///
/// # Why this needs its own report
/// A zero width or height produces exactly the same on-screen symptom as an undecodable format
/// - a flat magenta area - and only one of the two used to say so. Deduped by
/// `(where, format, width, height, type)` so a degenerate texture bound on every draw of a
/// frame costs one line, not one per texel.
pub(crate) fn report_degenerate_texture(whence: &str, t: &BoundTexture) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<(String, u32, u32, u32, u32)>>> = Mutex::new(None);
    let key = (
        whence.to_string(),
        t.base_format,
        t.width,
        t.height,
        t.tex_type,
    );
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert(key) {
        return;
    }
    eprintln!(
        "gxm texture: a bound texture has NO EXTENT ({}x{}, base format {:#04x}, type {}) in {}          - every draw sampling it is painted MAGENTA",
        t.width, t.height, t.base_format, t.tex_type, whence
    );
}

pub(crate) fn report_undecodable_texture_format(base_format: u32, tex_type: u32) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<u32>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert(base_format) {
        return;
    }
    eprintln!(
        "gxm texture: base format {base_format:#04x} (type {tex_type}) has no texel decode - \
         every draw sampling it is painted MAGENTA"
    );
}

/// A 16-bit UNORM lane reduced to the shared RGBA8 seam, in integers.
///
/// THIS IS THE SAME NUMBER `(raw as f32 / 65535.0 * 255.0).round()` PRODUCES, and it is
/// asserted to be over all 65,536 inputs by
/// `the_integer_sixteen_bit_reductions_match_the_float_ones`.
///
/// Exactly, not nearly: the float form can only differ where the true value lands on a half,
/// which needs `510 * raw == (2k+1) * 65535`; 65535 and 510 share the factor 255, so that
/// reduces to `2 * raw == (2k+1) * 257` - an even number equal to an odd one, which has no
/// solution. So round-to-nearest is unambiguous and the integer form is it.
///
/// # Why it is worth having at all
/// The float form is a divide, a clamp, a multiply and a call to `roundf` - a libm call in
/// wasm - PER TEXEL. MEASURED on a retail golf title, browser, real GPU: the single-channel
/// 16-bit family is **151.9 MB of the run's 270.5 MB of texture decode**, the largest of any
/// format, and `decode_uncompressed_at` was 2.4% of the whole worker thread in a GAMEPLAY
/// window where it decodes half a megabyte a frame. A load decodes hundreds of times that.
#[inline]
pub(super) fn unorm16_to_u8(raw: u16) -> u8 {
    ((raw as u32 * 255 + 32767) / 65535) as u8
}

/// A 16-bit SNORM lane reduced the same way: negatives clamp to zero (the seam is unsigned),
/// and the positive half divides by 32767. Pinned by the same test, over all 65,536 inputs.
#[inline]
pub(super) fn snorm16_to_u8(raw: u16) -> u8 {
    let v = raw as i16;
    if v <= 0 {
        return 0;
    }
    ((v as u32 * 255 + 16383) / 32767) as u8
}

/// Route a single-channel (U8/S8) texel to straight RGBA per its GXM `SWIZZLE1`
/// selector (already reduced to `(format >> 12) & 0x7` by the caller, exactly as
/// `swizzle4` receives its selector).
///
/// # THE SELECTOR NAMES ITS COMPONENTS HIGH-TO-LOW, i.e. ALPHA FIRST AND RED LAST
///
/// `SceGxmTextureSwizzle1Mode` gives the eight modes as `R`, `000R`, `111R`, `RRRR`, `0RRR`,
/// `1RRR`, `R000`, `R111`. The header names them and nothing more, and the four-letter names
/// read equally well in either direction - `R111` is "the byte in red, ones elsewhere" if the
/// name runs R,G,B,A, and "ones in rgb, the byte in ALPHA" if it runs A,B,G,R. The two readings
/// are exact mirrors of each other (`000R` <-> `R000`, `111R` <-> `R111`, `0RRR` <-> `RRR0`),
/// so no amount of re-reading the header settles it. **This used to take the first reading, and
/// it was wrong.**
///
/// MEASURED on a golf title, which is the only kind of evidence there is here. Its single-channel
/// textures use exactly three of the eight modes - `1RRR` x485, `R000` x1052 and `R111` x5 in
/// one frame - and under the low-to-high reading those decode to `[1,r,r,r]`, `[r,0,0,0]` and
/// `[r,1,1,1]`: one of them opaque with the byte in three channels, one of them **alpha zero on
/// a thousand bindings**, and one of them a texture whose only varying channel is RED. The last
/// is the title's GLYPH ATLAS, and its fragment program is a flat `texel * vertex_colour` on all
/// four channels, so that reading paints every string as a CYAN BOX with pale letters - which is
/// exactly what the screen showed.
///
/// Under the high-to-low reading the same three modes are `1RRR` = opaque greyscale, `R000` =
/// black with the byte as coverage, `R111` = white with the byte as coverage: the three roles a
/// single-channel texture actually has (a luminance/detail map, a dark mask, a font atlas). The
/// glyph atlas then composites as `vertex_colour` with `alpha = coverage`, and the text renders.
///
/// `RRRR` is identical either way, and no title in any captured corpus uses `000R`, `111R` or
/// `0RRR` - so the mirrored pair below is pinned by the modes that ARE used and left consistent
/// for the ones that are not.
///
/// `SWIZZLE2` carries the same ambiguity and is read the same way, high to low - see [`swizzle2`].
pub(super) fn swizzle1(r: u8, swizzle: u32) -> [u8; 4] {
    match swizzle {
        // A one-letter name says only which channel is defined, so it reads the same way round:
        // the byte in red, opaque.
        0 => [r, 0, 0, 255],     // R
        1 => [r, 0, 0, 0],       // 000R
        2 => [r, 255, 255, 255], // 111R
        3 => [r, r, r, r],       // RRRR
        4 => [r, r, r, 0],       // 0RRR
        5 => [r, r, r, 255],     // 1RRR - opaque greyscale
        6 => [0, 0, 0, r],       // R000 - black, the byte as coverage
        _ => [255, 255, 255, r], // R111 (7) - white, the byte as coverage: a font atlas
    }
}

/// Route a two-channel texel to straight RGBA per its GXM `SWIZZLE2` selector, with `r`
/// the low (first) lane and `g` the high (second) lane.
///
/// The name reads HIGH TO LOW, the way the four-channel names (`ABGR`: alpha in the top byte)
/// and [`swizzle1`] read: a four-letter name lists alpha, blue, green, red, and its `R` / `G`
/// are the texel's low and high lanes. A two-letter name lists only green and red, with blue 0
/// and alpha opaque.
///
/// # This was read the other way round, and a whole title vanished
/// It read left to right (`GRRR` as red = high lane, alpha = low lane). MEASURED on a 2D title
/// whose every sprite is a `U8U8 GRRR` atlas - black silhouettes with their coverage in the high
/// lane: alpha came from the LUMINANCE, so every black shape was fully transparent and the scene
/// target held nothing but a few grey edges. Read high to low, `GRRR` is the luminance/alpha pair
/// that atlas is (grey from the low lane, coverage from the high one), and the scene draws.
pub(super) fn swizzle2(r: u8, g: u8, swizzle: u32) -> [u8; 4] {
    match swizzle {
        1 => [r, g, 0, 0],   // 00GR
        2 => [r, r, r, g],   // GRRR - luminance, coverage
        3 => [g, g, g, r],   // RGGG
        4 => [r, g, r, g],   // GRGR
        5 => [g, r, 0, 0],   // 00RG
        _ => [r, g, 0, 255], // GR
    }
}

/// Permute four memory-order lanes (`b0` = least-significant byte .. `b3` =
/// most-significant) into straight RGBA per a GXM `SWIZZLE4` selector. The swizzle
/// names channels most-significant to least-significant, and the texel's MSB is the
/// high memory byte `b3` (little-endian), so e.g. ARGB is `b3=A, b2=R, b1=G, b0=B`,
/// giving RGBA `[b2, b1, b0, b3]` - which correctly keeps a low-alpha byte as alpha
/// rather than turning it into a color channel.
pub(super) fn swizzle4(b0: u8, b1: u8, b2: u8, b3: u8, swizzle: u32) -> [u8; 4] {
    match swizzle {
        1 => [b2, b1, b0, b3], // ARGB
        2 => [b3, b2, b1, b0], // RGBA
        3 => [b1, b2, b3, b0], // BGRA
        _ => [b0, b1, b2, b3], // ABGR
    }
}

/// [`swizzle4`] over 16-bit lanes, for the half seam. The selector means the same thing - it
/// names CHANNELS, not byte widths - so the permutation is identical and only the lane type
/// differs; `swizzle4_agrees_with_swizzle4_u16` is the test that keeps the two from drifting.
pub(super) fn swizzle4_u16(l0: u16, l1: u16, l2: u16, l3: u16, swizzle: u32) -> [u16; 4] {
    match swizzle {
        1 => [l2, l1, l0, l3], // ARGB
        2 => [l3, l2, l1, l0], // RGBA
        3 => [l1, l2, l3, l0], // BGRA
        _ => [l0, l1, l2, l3], // ABGR
    }
}

/// Byte offset of one texel of an UNCOMPRESSED texture, honouring the swizzled (Morton)
/// layout exactly as [`texel_rgba_face`] does.
///
/// Factored out rather than duplicated because a second copy of this addressing is how the
/// two decoders would come to disagree about where a texel is - and a texture read at the
/// wrong offset produces plausible values, not obvious garbage.
pub(super) fn texel_byte_offset(t: &BoundTexture, face: u32, x: u32, y: u32) -> usize {
    let bytes = block_layout(t.base_format).map_or(4, |(_, _, b)| b);
    let face_base = (face * t.face_bytes) as usize;
    if swizzled_type(t.tex_type) {
        let pw = t.width.next_power_of_two();
        let ph = t.height.next_power_of_two();
        face_base + (morton_index(x, y, pw, ph) * bytes) as usize
    } else {
        face_base + (y * t.stride + x * bytes) as usize
    }
}

/// The recovered rendering intent of one draw: how its interleaved vertex maps to
/// position/texcoord/color, what coordinate space its positions live in, whether it
/// samples a texture, and the texcoord divisor. Shared by the software rasterizer and
/// the [`RenderScene`](vitars_platform::gpu::RenderScene) builder so the two paths
/// make identical per-draw decisions - the GPU renderer stays the faithful twin of
/// the CPU oracle.
pub(super) struct DrawInterp {
    pub(super) layout: Layout,
    pub(super) space: Space,
    /// The texture the draw samples (its first bound texture), or `None` if it reads
    /// no texcoord.
    pub(super) textured: bool,
    /// Divisor applied to texcoords to normalize atlas-in-pixels coords to [0,1].
    pub(super) uv_div: [f32; 2],
    /// Skip the draw entirely: it carries neither a texcoord nor a per-vertex color, so
    /// its fragment color comes only from the (uncaptured) fragment program / a uniform
    /// we cannot interpret. Such position-only geometry is typically a full-screen effect
    /// pass (a fog/tint/clear over an NDC cover triangle); with no color source we would
    /// otherwise fall back to OPAQUE WHITE and white out the background wherever nothing
    /// draws over it. Skipping (leaving what is behind) is the strictly-safer fallback -
    /// an invisible pass we can't reproduce, not a screen-filling white artifact.
    pub(super) skip: bool,
}

/// Latch for the once-per-run notice that shader-expanded draws are being skipped.
pub(super) static SKIPPED_EXPANDED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Latch for the once-per-run notice that a frame held a scene with no colour surface,
/// so [`render_frame_chain`] could not place it in the chain.
pub(super) static UNPLACED_SCENE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Latch for the once-per-run notice that post-process passes are being skipped.
pub(super) static SKIPPED_POST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Latch for the once-per-run notice that a pass was dropped for having a zero-sized
/// target.
pub(super) static ZERO_SIZED_TARGET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Print `msg` the first time this latch is raised. Used for "the renderer cannot
/// reproduce this class of draw" notices, which are properties of the title's shaders and
/// so would otherwise repeat every frame forever.
pub(super) fn report_once(latch: &std::sync::atomic::AtomicBool, msg: &str) {
    if !latch.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("{msg}");
    }
}

/// Whether a non-MVP draw's positions are already in NORMALIZED DEVICE coordinates: the
/// whole position bounding box lies inside [-1, 1] and spans a real area.
///
/// # Why this is not a refinement
/// "A texcoord means a pixel-space sprite" is a guess about what a 2D draw is for, and a
/// composite's fullscreen blit breaks it: it reads a texcoord (it is sampling the world
/// that earlier passes rendered) while its positions are the NDC corners `+-1`. Read as
/// PIXEL coordinates those corners are a FOUR-PIXEL quad in the top-left of the screen -
/// so the entire 3D view composited into a dot, and the finished frame was a correct HUD
/// over black. Which is indistinguishable, by eye, from the world never having been drawn.
///
/// The positions themselves settle it and no guess is needed: nothing measured in pixels
/// on a 960x544 panel fits inside a two-unit box, and a fullscreen NDC quad fills it
/// exactly. The area requirement keeps a genuinely sub-pixel 2D element (which would be
/// invisible either way) from being stretched across the screen.
pub(super) fn positions_are_ndc(d: &Draw, layout: &Layout) -> bool {
    let stride = d.vertex_stride.max(1) as usize;
    let nverts = d.vertices.len() / stride.max(1);
    if nverts == 0 {
        return false;
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    for i in 0..nverts {
        let v = decode_vertex(d, layout, i);
        for k in 0..2 {
            if !v.pos[k].is_finite() {
                return false;
            }
            lo[k] = lo[k].min(v.pos[k]);
            hi[k] = hi[k].max(v.pos[k]);
        }
    }
    let inside = lo.iter().chain(hi.iter()).all(|c| c.abs() <= 1.001);
    let spans = (hi[0] - lo[0]) >= 0.5 || (hi[1] - lo[1]) >= 0.5;
    inside && spans
}

/// Indexed variant of [`positions_are_ndc`] for small draws: a fullscreen/post quad
/// whose uniform bank reaches sixteen floats is not an MVP draw, however large its
/// parameter bank. Bounded to 64 indices so geometry never pays the walk.
pub(super) fn indexed_positions_are_ndc(d: &Draw, layout: &Layout) -> bool {
    let count = d.index_count as usize;
    if !(3..=64).contains(&count) {
        return false;
    }
    let stride = d.vertex_stride.max(1) as usize;
    let nverts = d.vertices.len() / stride;
    let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    for i in 0..count {
        let v = index_at(d, i);
        if v >= nverts {
            return false;
        }
        let v = decode_vertex(d, layout, v);
        for k in 0..2 {
            if !v.pos[k].is_finite() {
                return false;
            }
            lo[k] = lo[k].min(v.pos[k]);
            hi[k] = hi[k].max(v.pos[k]);
        }
    }
    let inside = lo.iter().chain(hi.iter()).all(|c| c.abs() <= 1.001);
    let ndc = inside && (hi[0] - lo[0]) >= 0.5 && (hi[1] - lo[1]) >= 0.5;
    // Pixel-space fullscreen quad: origin-anchored, panel-sized span, and
    // depth-write off, as post passes are; a depth-writing chunk in large
    // object units stays MVP.
    let pixel = d.render_state.front_depth_write == SCE_GXM_DEPTH_WRITE_DISABLED
        && lo.iter().all(|c| *c >= -0.001)
        && hi.iter().all(|c| *c <= 4096.0)
        && (hi[0] - lo[0]) >= 32.0
        && (hi[1] - lo[1]) >= 32.0;
    ndc || pixel
}

/// Recover a draw's [`DrawInterp`] the same way for both render paths.
pub(super) fn interpret_draw(d: &Draw) -> DrawInterp {
    interpret_draw_for(d, false)
}

/// [`interpret_draw`], with the per-vertex classification SKIPPED when the draw will be
/// rendered by the guest's own recompiled shaders.
///
/// Two of this function's outputs are decided by walking every vertex of the draw: whether a
/// 2D draw is in pixel or NDC space (`positions_are_ndc`) and the texcoord divisor (the
/// max-UV scan). Both feed the FIXED-FUNCTION packing and nothing else - the recompiled path
/// takes the guest's own vertex stream and shaders and never reads them. MEASURED in the
/// browser, one title's race, V8 worker profile: `decode_vertex` under `interpret_draw` under
/// `RenderSceneBuilder::build` was **4.1% of the whole thread** - the largest single engine
/// function - on draws whose fixed-function form was then discarded. The walk `build` itself
/// does was already gated on the same test; this gates the classifier's.
pub(super) fn interpret_draw_for(d: &Draw, recompiled: bool) -> DrawInterp {
    let layout = layout_of(d);
    // Recover the draw's coordinate space (see `Space`). A 4x4 MVP uniform is the 3D
    // cube path (depth-tested, opaque). Otherwise a 2D draw: a texcoord marks a
    // pixel-space sprite, a bare position is an NDC fullscreen pass.
    // On the recompiled path space only gates culling: a small NDC quad is a
    // fullscreen pass even when its parameter bank reaches sixteen floats, and
    // the sticky guest cull mode must not cull it.
    let space = if recompiled && indexed_positions_are_ndc(d, &layout) {
        Space::Ndc
    } else if d.uniforms.len() >= 16 {
        let mut m = [0f32; 16];
        m.copy_from_slice(&d.uniforms[..16]);
        Space::Mvp(m)
    } else if recompiled {
        // Either 2D space is a dead answer here; NDC is the one that costs no walk.
        Space::Ndc
    } else if layout.uv_off.is_some() && !positions_are_ndc(d, &layout) {
        Space::Pixel
    } else {
        Space::Ndc
    };
    // Texture the draw only if it actually reads a texcoord; a sticky texture binding
    // left over from a previous draw must not tint an untextured fill.
    let textured = layout.uv_off.is_some() && !d.textures.is_empty();

    // Texcoord divisor. A 2D UI text quad can index a font atlas in PIXEL units (coords
    // well past 1), which we normalize by the texture size. A 3D mesh (MVP space) instead
    // uses normalized coords that legitimately exceed 1 to TILE the texture (REPEAT wrap),
    // e.g. a ground plane whose detail texture repeats ~17x - dividing those by the texture
    // size would collapse the whole surface onto one corner texel (a flat smear). So only
    // apply the texel-unit normalization to non-MVP (2D) draws; 3D UVs pass through and the
    // sampler's REPEAT wrap handles the tiling.
    let uv_div = match (textured, d.albedo()) {
        (true, Some(tex)) if !recompiled && !matches!(space, Space::Mvp(_)) => {
            let stride = d.vertex_stride.max(1) as usize;
            let nverts = d.vertices.len() / stride;
            let mut max_uv = 0f32;
            for i in 0..nverts {
                let vv = decode_vertex(d, &layout, i);
                max_uv = max_uv.max(vv.uv[0].abs()).max(vv.uv[1].abs());
            }
            if max_uv > 1.5 {
                [tex.width.max(1) as f32, tex.height.max(1) as f32]
            } else {
                [1.0, 1.0]
            }
        }
        _ => [1.0, 1.0],
    };
    // Position-only geometry (no texcoord AND no per-vertex color) has no color source
    // we can honor - see `DrawInterp::skip`. Skip it rather than paint opaque white.
    //
    // A shader-expanded draw is skipped for the same reason one step earlier: its stream
    // holds sprite RECORDS, not vertices, so there is no primitive here to rasterize at
    // all. Joining the records as triangles stretches one textured smear across unrelated
    // sprite centres - which is exactly how a shadow-blob pass reads on screen as a
    // striped quad welded to the object casting it.
    let skip = d.shader_expanded || (layout.uv_off.is_none() && layout.color_off.is_none());
    DrawInterp {
        layout,
        space,
        textured,
        uv_div,
        skip,
    }
}

