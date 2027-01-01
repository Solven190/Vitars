//! Browser mentions in this file are the retired browser build's
//! measurements, kept as evidence; there is no browser host.

use super::*;
use crate::capture::{BoundTexture, Draw, RenderState, Scene};

use std::sync::Arc;
use vitars_platform::gpu::{
    CompressedUpload, DrawSpace, GXM_VERTEX_STRIDE, GxmDraw, GxmTexture, RenderScene,
};

/// Map the software rasterizer's internal [`Space`] to the neutral GPU
/// [`DrawSpace`] the renderer consumes. One-to-one; kept as a small function so the
/// two enums can not drift silently.
pub(super) fn to_draw_space(space: &Space) -> DrawSpace {
    match space {
        Space::Mvp(m) => DrawSpace::Mvp(*m),
        Space::Ndc => DrawSpace::Ndc,
        Space::Pixel => DrawSpace::Pixel,
    }
}

/// Rewrite one built draw to a single face's state: the
/// face's depth function, write, bias and fragment enable,
/// its stencil words on both faces (the pass is culled to
/// that face, so the other face's words never apply), and
/// two-sided off. See `silent_state::back_face_plan`.
fn apply_face_state(draw: &mut GxmDraw, state: &RenderState, back: bool, cull_mode: u32) {
    let stencil = if back {
        let mut words = draw.stencil;
        words[..7].copy_from_slice(&draw.stencil[7..]);
        words
    } else {
        let mut words = draw.stencil;
        words[7..].copy_from_slice(&draw.stencil[..7]);
        words
    };
    draw.stencil = stencil;
    draw.two_sided = false;
    draw.opaque = matches!(draw.space, DrawSpace::Mvp(_))
        && (if back {
            state.back_depth_write
        } else {
            state.front_depth_write
        }) != SCE_GXM_DEPTH_WRITE_DISABLED;
    if let Some(gxp) = draw.gxp.as_mut() {
        gxp.cull_mode = cull_mode;
        gxp.stencil = stencil;
        gxp.two_sided = false;
        gxp.blend = !draw.opaque;
        if back {
            gxp.depth_write = state.back_depth_write != SCE_GXM_DEPTH_WRITE_DISABLED;
            gxp.depth_func = state.back_depth_func;
            gxp.depth_bias = (state.back_depth_bias_factor, state.back_depth_bias_units);
            gxp.fragment_program_enabled =
                state.back_fragment_program_enable != SCE_GXM_FRAGMENT_PROGRAM_DISABLED;
        } else {
            gxp.depth_write = state.front_depth_write != SCE_GXM_DEPTH_WRITE_DISABLED;
            gxp.depth_func = state.front_depth_func;
            gxp.depth_bias = (state.front_depth_bias_factor, state.front_depth_bias_units);
            gxp.fragment_program_enabled =
                state.front_fragment_program_enable != SCE_GXM_FRAGMENT_PROGRAM_DISABLED;
        }
    }
}

/// An EXACT identity fingerprint of a captured texture, used to cache its decode (here)
/// and its GPU upload (in the renderer). It folds the control words (address, format,
/// swizzle, type, geometry), the sampler state, and the IDENTITY of the pixel buffer.
/// FNV-1a/64.
///
/// # Why the buffer's identity and not its contents
/// This used to fold a 256-byte STRIDED SAMPLE of the pixels, on the reasoning that it
/// would notice a same-address atlas whose contents changed without hashing every byte.
/// A sample is not a proof: a content change the stride steps over reused a stale DECODE,
/// however exactly the capture had compared the bytes. So the whole per-scene `memcmp`
/// upstream ([`TextureSnapshots`], 40% of a race frame) was buying an exactness this key
/// then threw away - end-to-end detection was sampled either way.
///
/// The capture already answers the question exactly, and its answer is the buffer: it hands
/// back the SAME `Arc` when the bytes are unchanged and a NEW one when they are not
/// (including on the re-read path, which compares before allocating). So the buffer's
/// address IS "these are the same pixels" - no sampling, and no hashing of a 4 MB atlas
/// either. `RenderSceneBuilder::decode_cache` holds a strong reference to the buffer it
/// keyed on, which is what makes the address valid as a key: without it a freed buffer's
/// address could be reused by a different texture. `TextureSnapshots::means` is keyed the
/// same way for the same reason.
///
/// Two distinct buffers holding identical bytes get two entries. That is wasteful, never
/// wrong, and the capture avoids it wherever it can tell.
pub(super) fn tex_key(t: &BoundTexture) -> u64 {
    // NINE ROUNDS, NOT SEVENTY-TWO. This ran FNV one BYTE at a time over nine 64-bit
    // values, and it is called once per bound texture per draw - **4,632 times per presented
    // frame** on a race, which is a third of a million xor-multiply rounds to look up a cache.
    //
    // The mixer is the crate's own ([[crate::fasthash]]): rotate, xor, multiply, a round per
    // WORD. The rotate is what makes that admissible where a word-at-a-time FNV would not be -
    // plain `h ^= word; h *= odd` is linear mod 2^64 and cannot diffuse bit 63, which is the
    // flaw that made a geometry cache render another draw's mesh
    // ([[vitars-content-hash-cache-must-verify]]). A finaliser avalanche follows, because
    // this value is used as a cache KEY with no verification behind it, and the inputs here
    // (an address, a format, two dimensions) differ in low bits far more often than high ones.
    let mut st = crate::fasthash::FxHasher::default();
    let mut h: u64 = 0;
    let mut mix = |v: u64| {
        use std::hash::Hasher;
        st.write_u64(v);
        h = st.finish();
    };
    mix(t.data_addr as u64);
    mix(t.base_format as u64);
    mix(t.swizzle as u64);
    mix(t.tex_type as u64);
    mix(((t.width as u64) << 32) | t.height as u64);
    mix(((t.stride as u64) << 32) | t.pixels.len() as u64);
    // The SAMPLER state belongs in the key too. It does not change the decoded pixels, but the
    // cached `GxmTexture` carries it to the renderer, so leaving it out hands the second binding
    // of the same image the FIRST binding's filter and wrap modes.
    mix((t.mag_filter as u64) << 32 | t.min_filter as u64);
    mix((t.u_addr_mode as u64) << 32 | t.v_addr_mode as u64);
    mix(t.lod_min as u64);
    // The DECLARED mip count and the mip filter, for the same reason: the cached
    // `GxmTexture` carries both to the renderer, where the declaration decides whether a
    // chain is generated and how far it runs. Two bindings of one image differing only in
    // declared levels - a level-0 snapshot either way, on a backend with no compressed
    // consumer - must not share the first binding's chain decision.
    mix((t.declared_levels as u64) << 32 | t.mip_filter as u64);
    // GAMMA belongs here for the same reason: it does not change the decoded bytes, but it
    // changes the FORMAT they are uploaded through (sRGB decodes on fetch), so two bindings of
    // one image differing only in gamma must not share a cache entry.
    mix(t.gamma as u64);
    // The YUV conversion profile changes the decoded pixels themselves, and it is
    // context state the same buffer can be rebound under - it belongs in the key.
    mix(t.yuv_profile as u64);
    // THE PIXEL BUFFER'S IDENTITY, WHICH IS A MINTED NUMBER AND NOT ITS ADDRESS.
    //
    // This folded `pixels.as_ptr()`, and an address is only an identity while the buffer is
    // ALIVE. It is not: the snapshot layer frees a texture's buffer and allocates a new one
    // the moment the guest rewrites that texture, and an allocator that hands the freed
    // address straight back gives the NEW contents the SAME key as the old - so this cache
    // returns the previous upload for bytes that have changed, with nothing to report it.
    //
    // MEASURED: a change that moved nothing but allocation addresses took the frame's texture
    // expansions from 1.25-1.54 MB to 4.31-4.72 MB over the same draws and the same textures
    // built. Work does not appear from nowhere - what moved was how often an address was
    // recycled, which is the one input a cache key must not depend on.
    //
    // `pixels_id` is minted once per buffer and never reused in a run, so two different
    // buffers cannot collide here however the allocator behaves, and two snapshots that share
    // an `Arc` - which is exactly when the snapshot layer has PROVEN the bytes identical -
    // share an id and keep hitting. See [`crate::capture::BoundTexture::pixels_id`].
    mix(t.pixels_id);
    // The avalanche. `splitmix64`'s finaliser: two xor-shift-multiply rounds, which is what
    // turns a rotate-xor-multiply accumulator into a value whose every bit depends on every
    // input bit. Three instructions' worth of insurance on a key nothing verifies.
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// [`tex_key`] plus WHAT WILL BE UPLOADED: the block format, its byte count, and whether it was
/// transcoded. The identity the renderer's view cache needs - see the note at the use site for
/// the pair that shares a decode key and cannot share a GPU texture.
pub(super) fn upload_key(key: u64, compressed: Option<&CompressedUpload>) -> u64 {
    let tag = match compressed {
        None => 0u64,
        Some(c) => {
            // The FORMAT and the SIZE, which together separate every upload this path can
            // produce for one guest texture. A `u64` of both rather than a boolean: a texture
            // encoded to BC1 and the same one encoded to BC3 are different GPU textures, and a
            // tier that encoded fewer levels is a different one again.
            1 | ((c.format as u64) << 8)
                | ((c.transcoded as u64) << 16)
                | ((c.levels as u64) << 24)
                | ((c.byte_len() as u64) << 32)
        }
    };
    // The same finaliser `tex_key` ends with, for the same reason: this is a cache key with
    // nothing verifying it, and `tag` differs in low bits only.
    let mut h = key ^ tag.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// A texture's IDENTITY as a bound resource - the guest address, format and shape, WITHOUT
/// the pixel buffer's address.
///
/// [`tex_key`] answers "are these the same decoded bytes", which is what a decode cache
/// wants and why it folds the buffer's address. Sprite identity is a different question:
/// two frames of a title showing the same sprite are two different SNAPSHOTS of the same
/// guest texture, so they hold different buffers by construction, and keying a sprite on
/// `tex_key` means a sprite never matches itself from one frame to the next. That silently
/// disabled `scroll_drift` and `sprite_motion` - the two things a 2D title is driven by -
/// and it is the kind of break that looks like the game moving, not like a bug.
///
/// The SLOT a decode belongs to: everything [`tex_key`] folds except the pixel buffer's
/// address, which is exactly "the same guest texture, bound the same way".
///
/// Two decodes with the same slot key differ only in their contents, so the newer one has
/// replaced the older - see [`RenderSceneBuilder::decode_slots`]. The sampler state is in
/// here for the same reason it is in [`tex_key`]: two bindings of one image that differ only
/// in filter or gamma are two legitimate entries, and calling them one slot would make each
/// draw evict the other's.
pub(super) fn tex_slot_key(t: &BoundTexture) -> u64 {
    let mut h = tex_binding_key(t);
    for v in [
        (t.mag_filter as u64) << 32 | t.min_filter as u64,
        (t.u_addr_mode as u64) << 32 | t.v_addr_mode as u64,
        t.gamma as u64,
        (t.declared_levels as u64) << 32 | t.mip_filter as u64,
    ] {
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// So this is what a SPRITE folds: what the guest bound, not what we copied out of it.
pub(super) fn tex_binding_key(t: &BoundTexture) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    };
    mix(t.data_addr as u64);
    mix(t.base_format as u64);
    mix(t.swizzle as u64);
    mix(t.tex_type as u64);
    mix(((t.width as u64) << 32) | t.height as u64);
    mix(((t.stride as u64) << 32) | t.pixels.len() as u64);
    h
}

/// Builds a neutral [`RenderScene`] from a captured GXM [`Scene`] for the GPU
/// renderer, reusing the exact per-draw interpretation ([`interpret_draw`]) and
/// texture decode ([`decode_texture_rgba8`]) the software rasterizer uses, so the
/// GPU output matches the CPU oracle. Holds a cross-frame texture-decode cache keyed
/// by [`tex_key`] so an unchanged atlas is decoded once and thereafter only its
/// shared `Arc` is handed back; persist one builder across a run's frames to keep the
/// cache warm.
/// One frame's derived `GxpTex` list for a captured binding set, and the set it came from.
/// See [`RenderSceneBuilder::gxp_tex_sets`].
pub(super) struct GxpTexSet {
    /// The capture's own list, held so its ADDRESS stays a valid identity.
    src: Arc<[BoundTexture]>,
    out: Arc<[vitars_platform::gpu::GxpTex]>,
    /// Every [`tex_key`] this list was derived from, so a cross-frame hit can do the ONE thing
    /// a fresh derivation would still owe: stamp each decode as used by this frame. See
    /// [`RenderSceneBuilder::gxp_textures`] - a key that is no longer in `decode_used` is a
    /// decode this cache's `GxmTexture` has outlived, and it is what refuses the hit.
    keys: Box<[u64]>,
    /// The `decode_epoch` this entry was last USED in - what bounds how long a set nothing
    /// draws any more keeps its pixels alive. Not a validity test: see `gxp_textures`.
    used: u64,
}

/// One derived `GxpAttr` list, and the attribute list it came from.
/// See [`RenderSceneBuilder::gxp_attr_sets`].
pub(super) struct GxpAttrSet {
    src: Arc<[crate::capture::VertexAttribute]>,
    out: Arc<[vitars_platform::gpu::GxpAttr]>,
}

/// How many derived sets either cache holds before dropping the lot.
///
/// A frame binds a couple of dozen distinct sets; this is generous by two orders of magnitude
/// so a title that cycles materials never thrashes, and dropping an entry costs a re-derivation
/// and never an answer.
pub(super) const GXP_SET_CACHE_CAP: usize = 2048;

pub struct RenderSceneBuilder {
    /// Whether a draw carrying a shader payload can SKIP its fixed-function representation.
    ///
    /// True only when the recompiler is live AND the fixed-function fallback is refused, which
    /// is the shipped configuration: there, the renderer either draws the guest's real shaders
    /// or hard-fails, so the canonical vertex buffer, the CPU-culled index buffer, the
    /// per-vertex screen projection and the albedo decode are provably dead - they are built,
    /// paid for per vertex, and then skipped by a `continue` in `encode`. Read once here rather
    /// than per draw.
    ///
    /// It is deliberately NOT "the recompiler is live": with the fallback allowed, a pair that
    /// fails to link still needs all of it, and producing an empty draw instead would lose
    /// geometry silently.
    gxp_only: bool,
    /// Decoded textures by [`tex_key`], each holding a strong reference to the SOURCE pixel
    /// buffer it was keyed on. The reference is not decoration: the key folds that buffer's
    /// address, and a freed buffer's address can be reused by an unrelated texture.
    decode_cache: crate::fasthash::FxHashMap<u64, (GxmTexture, Arc<[u8]>)>,
    /// Per cached decode: `(the frame it was last used on, the decoded bytes it holds)`.
    ///
    /// # Why the budget cannot be enforced by clearing
    /// This cache used to be emptied WHOLESALE when it went over budget. That is safe - the
    /// keys fold the source bytes, so a re-decode is only work - but its failure shape is a
    /// cliff, not a slope: once a title's per-frame working set exceeds the budget the clear
    /// fires part-way through EVERY frame, evicting exactly what the next frame is about to
    /// ask for, and the cross-frame hit rate goes to zero rather than down.
    ///
    /// MEASURED on one title's campaign map, on the target phone (PowerVR D-series):
    /// `0.97 cache clears` per frame, 225 textures and 51 MB RE-DECODED every frame,
    /// `build 718.3 ms` of an `878.2 ms` render against `cpu 94.1 ms` - the render was 90% of
    /// the frame and the decode was 82% of the render. 1 fps. Nothing about that frame was a
    /// shader or a draw-call problem; it was this cache missing every single time.
    ///
    /// So eviction is per entry, it never takes something the frame in flight has already
    /// used, and the budget is floored at one frame's working set - see
    /// [`RenderSceneBuilder::decode_frame_high`].
    decode_used: crate::fasthash::FxHashMap<u64, (u64, usize)>,
    /// WHICH DECODE IS THE CURRENT ONE FOR A GIVEN GUEST TEXTURE: [`tex_slot_key`] ->
    /// [`tex_key`].
    ///
    /// The decode key folds the SOURCE BUFFER's address, because that is what makes it exact
    /// ("are these the same decoded bytes"). The consequence is that a texture the guest -
    /// or the engine, for a video picture - rewrites produces a BRAND NEW entry every time
    /// it changes, and the entry holding the previous contents stays until the budget
    /// notices it. On a movie that is a 0.75 MB picture arriving 30 times a second and an
    /// eviction pass nearly every frame, evicting whatever happened to be oldest.
    ///
    /// A slot is the same guest texture - same address, same format, same shape, same
    /// sampler state - so a new entry in a slot SUPERSEDES the one it displaces: the bytes
    /// it held are gone from guest memory and nothing can ask for them again. Dropping it
    /// there is not a policy but bookkeeping, and it is what keeps a video texture out of a
    /// budget it would otherwise churn.
    decode_slots: crate::fasthash::FxHashMap<u64, u64>,
    /// Bumped by [`RenderSceneBuilder::begin_frame`]. Entries stamped with it are in use by
    /// the frame being built and are not eviction candidates at any budget.
    decode_epoch: u64,
    /// THE FINISHED `GxpTex` LIST FOR ONE CAPTURED BINDING SET, PER FRAME.
    ///
    /// Keyed by the IDENTITY of the capture's `Arc<[BoundTexture]>` (its pointer and length,
    /// with the source held strongly so a freed address cannot be recycled into a stale hit -
    /// the same discipline as `tex_key` [[vitars-an-address-is-not-an-identity]]).
    ///
    /// # Why it is exactly equivalent, which is the only thing that makes it admissible
    /// The capture hands every draw with the same bindings ONE `Arc`
    /// (`TextureSnapshots::snapshot_sets`), and `texture()` is a pure function of each
    /// `BoundTexture` apart from two SIDE EFFECTS: the `decode_used` stamp that keeps an entry
    /// out of this frame's eviction, and the `decode_frame_bytes` tally. Both are PER FRAME and
    /// idempotent within one - the stamp writes the current epoch, and the tally adds only on
    /// the first sighting in a frame. So re-deriving the list once per frame per set performs
    /// every effect the per-draw derivation did, and the draws after the first in that frame
    /// were paying a hash and two map probes per bound unit to reproduce a list byte for byte.
    /// MEASURED on a retail sports title: **3,782 of those lookups a frame** over 672 draws,
    /// for about a dozen distinct sets.
    ///
    /// The epoch is part of the entry rather than the key so a set that survives into the next
    /// frame is REBUILT there (paying the stamp) instead of hit stale.
    gxp_tex_sets: crate::fasthash::FxHashMap<(usize, usize), GxpTexSet>,
    /// The same, for the `GxpAttr` list - which has no side effects at all, being a pure
    /// rewrite of the vertex PROGRAM's own declared attributes. The capture already shares
    /// those (`capture::Draw::attributes`), so this holds the derived form against the same
    /// identity and no epoch is needed.
    gxp_attr_sets: crate::fasthash::FxHashMap<(usize, usize), GxpAttrSet>,
    /// The largest ONE-FRAME decode working set seen, and the floor the budget is raised to.
    ///
    /// A cache that cannot hold one frame is worse than none: every entry it drops mid-frame
    /// is re-decoded before that same frame ends.
    ///
    /// # Why this floor cannot raise the PEAK heap
    /// The obvious objection is that a 330 MB floor adds 330 MB to a wasm heap that is already
    /// near what a phone will allow. It does not. Every decoded texture a frame samples is
    /// held by that frame's built scenes for as long as the frame is being built and encoded -
    /// the `GxmTexture`s carry `Arc`s to exactly these buffers - so the bytes are live during
    /// the frame whether or not a cache also references them. The floor only extends their
    /// LIFETIME across the frame boundary; the high-water mark is set by the frame itself and
    /// is unchanged. What it trades is memory held between frames against a re-decode, which
    /// is the trade a cache exists to make.
    decode_frame_high: usize,
    /// Bytes first touched by the CURRENT frame, accumulating toward [`Self::decode_frame_high`].
    decode_frame_bytes: usize,
    /// Decoded RGBA8 bytes held by `decode_cache`, against `decode_cache_budget_bytes`.
    decode_cache_bytes: usize,
    /// Keys this run has EVICTED and not yet seen come back, so a re-decode of one can be
    /// counted as thrash rather than as ordinary miss traffic. Keys only - the point is
    /// identity, and holding the pixels would defeat the eviction that put them here.
    decode_evicted: crate::fasthash::FxHashSet<u64>,
    /// Textures whose inline block encode the frame's budget REFUSED - see
    /// `inline_encode_budget_ms`. They were built and cached as RGBA8, which is correct and
    /// costs only memory, and a later frame drops a few of them from the cache so the next bind
    /// rebuilds and encodes them with a fresh budget.
    ///
    /// WITHOUT THIS THE DEFERRAL IS PERMANENT, and it silently traded a hitch for a leak: a
    /// cache HIT returns whatever was cached, so a texture refused once is RGBA8 for the rest
    /// of the run. MEASURED on a fighting title - the budget took the worst build frame from
    /// 226.8 ms to 18.5, and took the texture working set from 7 MB to 30.
    encode_deferred: Vec<u64>,
    /// The last reported "the whole scene was dropped" tally, so [`DropTally::report`]
    /// prints when the shape CHANGES rather than sixty times a second.
    last_empty: Option<DropTally>,
    /// Expanded triangle-LIST `u32` index buffers, keyed by the CONTENT of the guest index
    /// buffer they were expanded from plus the topology that decides the expansion.
    ///
    /// The expansion is a pure function of those inputs, and a title re-submits the same
    /// indices for its static geometry every frame - MEASURED at 0.74-0.98 MB of freshly
    /// allocated index bytes per frame mid-race, rebuilt from scratch sixty times a second
    /// to the same answer.
    ///
    /// Keyed by CONTENT, not by the source buffer's identity, and that is not a preference:
    /// the capture reads a draw's indices out of guest memory into a fresh allocation every
    /// frame and then REBASES them in place, so the buffer's address is different every
    /// frame and an identity key would never hit once while growing without bound. Hashing
    /// the bytes is O(n) but sequential, and it replaces an allocation plus an expansion of
    /// three times the size.
    index_cache: crate::fasthash::FxHashMap<IndexKey, (Arc<[u8]>, Arc<[u8]>)>,
    /// Guest state this builder hands the renderer
    /// unapplied, counted per built draw and logged
    /// aggregated over a window of scenes: see
    /// `silent_state`.
    silent_state: super::silent_state::SilentStateWindow,
}

/// What an expanded index buffer is a function of - see `RenderSceneBuilder::index_cache`.
///
/// # This was a CONTENT hash, and it stopped needing to be
/// The key used to be FNV-1a over the whole rebased index buffer, on the stated grounds that
/// "the capture reads a draw's indices into a fresh allocation every frame and then rebases them
/// in place, so the buffer's address is different every frame and an identity key would never hit
/// once while growing without bound". That was true and is not any more: the capture now shares
/// ONE rebased buffer across frames for a mesh the guest has not rewritten
/// (`TextureSnapshots::get_or_read_indices`), so its address is stable for exactly as long as its
/// contents are.
///
/// So the key is the buffer's IDENTITY, and the O(n) hash of every draw's indices is gone. The
/// cache holds a strong reference to the source buffer alongside the expansion, which is what
/// makes an address a valid key: without it a freed buffer's address could be reused by an
/// unrelated mesh and serve it someone else's triangles
/// ([[vitars-content-hash-cache-must-verify]] is the same lesson from the other side).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct IndexKey {
    /// The rebased index buffer's address, which the entry holds a strong reference to.
    buffer: usize,
    len: usize,
    index_count: u32,
    primitive: u32,
    index_format: u32,
}

/// What [`RenderSceneBuilder::build`] actually DID, in units neither engine has to have a
/// clock for.
///
/// `build` is the largest item in the browser's render half, and the browser has no
/// `std::time::Instant` at all - `encode_chain`'s inner split is structurally zero there for
/// exactly that reason. So the instrument that works on BOTH engines is a count of the work
/// itself: vertices walked, indices scanned, textures decoded. A count also survives the
/// comparison a time cannot, since the two engines run on different hardware: 41 us a draw
/// against 2 us a draw is only a mystery until one of them says it walked forty times as
/// many vertices.
///
/// Bumped once per draw (not per vertex), so the cost of the instrument is a handful of
/// relaxed adds per draw against the hundreds of thousands of vertices it counts.
/// Milliseconds on a monotonic clock, on both targets - see `gpu::now_ms`. The build phase
/// spans no host call, so it can use the plain wall clock rather than the scheduler's.
pub(super) fn build_now() -> f64 {
    vitars_platform::gpu::now_ms()
}

/// Whether [`RenderSceneBuilder::texture`]'s per-lookup millisecond counters are read at all.
///
/// THE INSTRUMENT COST SIX TIMES WHAT IT REPORTED, AND ONLY A SAMPLER COULD SAY SO.
///
/// `texture` took THREE clock reads for EVERY bound texture, hit or miss. A baseball title's
/// gameplay frame binds 1,352 of them, so that is ~4,000 `performance.now()` crossings a
/// frame - and in the browser a clock read is a wasm-to-JS crossing, not an instruction. A V8
/// worker profile of that title's live gameplay put `now` at 1.4% of the busy thread with 437
/// of its 480 samples under this one function, against the **0.09 ms a frame** `tex_key_ms`
/// was reporting. The phase table could never see it: a phase's own clock reads are charged
/// to whatever encloses them. [[vitars-instrument-failure-imitating-its-subject]]
///
/// So the key half is gated and the MISS half is not: a miss is rare (0.2 a frame in that
/// same window) and `tex_miss_ms` is the counter that named a fighting title's whole hitch,
/// so it keeps its two reads. The gate is `VITARS_PERF`, which is already what a run that
/// wants a millisecond breakdown sets, resolved ONCE rather than per lookup.
pub(super) fn build_timing_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::perf::enabled() || !build_fastpath())
}

/// `VITARS_BUILD_FASTPATH=0`: the NEGATIVE CONTROL arm for what `build` stopped doing.
///
/// Two changes, one knob, because they are one claim - *this frame derives nothing it derived
/// last frame, and times nothing it does not report*:
///   * [`build_timing_on`] - the three `performance.now()` crossings every bound texture paid.
///   * [`RenderSceneBuilder::gxp_textures`] - the per-set derived `GxpTex` list, which was
///     thrown away at every frame boundary and rebuilt for 314 of 536 draws.
///
/// Both are strictly LESS WORK for the SAME OUTPUT, so the picture is identical by
/// construction and this knob exists to price them, not to choose between them. One knob
/// rather than two because the rig resolves ~0.4 ms and neither is worth that alone.
pub(super) fn build_fastpath() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        vitars_platform::knobs::var("VITARS_BUILD_FASTPATH")
            .ok()
            .as_deref()
            != Some("0")
    })
}

#[derive(Default, Clone, Copy)]
pub struct BuildWork {
    /// Vertices decoded and transformed by the MAIN loop - the fixed-function
    /// representation, or an inline depth-range walk.
    pub verts_walked: u64,
    /// Vertices walked by PASS TWO, purely to measure the scene depth range for some other
    /// draw that reads it. This is the walk the two-pass gate exists to avoid.
    pub verts_deferred: u64,
    /// Indices read by the max-index scan that sizes the walk.
    pub indices_scanned: u64,
    /// Textures DECODED (a cache miss) and textures served from the decode cache.
    pub tex_decoded: u64,
    /// WHAT A TEXTURE *BUILD* ACTUALLY COSTS, IN MILLISECONDS, split from what a HIT costs.
    ///
    /// MEASURED on a fighting title in the desktop browser, and it is that title's whole hitch:
    /// the window mean builds ZERO textures a frame and costs 0.1 ms of build, while single
    /// frames build 15 and cost 43.8 ms, or build 26 and cost 217.2 ms - with `tex_expanded` at
    /// ZERO, so it is NOT the RGBA8 decode the counters beside it already name. A count without
    /// its price could not say that, and a price without the count could not either.
    ///
    /// `tex_key_ms` is charged on EVERY bound texture of every draw, hit or miss, because that
    /// key is computed before the cache is consulted - so a cheap-looking cached frame can be
    /// paying for it thousands of times.
    pub tex_miss_ms: f64,
    pub tex_key_ms: f64,
    pub tex_cached: u64,
    /// Draws served a whole `GxpTex` list from [`RenderSceneBuilder::gxp_tex_sets`] - i.e.
    /// draws that did NOT look a single bound texture up. Counted apart from `tex_cached`
    /// because the two answer different questions: that one is "the decode was cached", this
    /// one is "the lookup did not happen either", and the second is what the per-set cache
    /// bought. `tex_cached` falling while this rises is the fix working, not work vanishing.
    pub tex_set_reused: u64,
    /// Cache misses whose texels were actually EXPANDED to RGBA8, and the bytes that expansion
    /// produced.
    ///
    /// # Why this is separate from `tex_decoded`
    /// A miss builds a texture; it no longer decodes one ([`vitars_platform::gpu::Texels`]).
    /// In the shipped configuration a texture the GPU takes as blocks is never expanded at all,
    /// so `tex_decoded` counts the work that USED to happen and this counts what still does.
    /// Without the split, "3.7 textures decoded per frame" would keep reading as 3.7 whole-image
    /// decodes long after the decode stopped happening - a live counter whose name outlived what
    /// it counts, which is the failure the eviction-pass counter already taught once.
    ///
    /// Charged where the expansion happens, which is not where the texture was captured, so it
    /// lands in the process-wide tally rather than in a scene's own.
    pub tex_expanded: u64,
    pub tex_expanded_bytes: u64,
    /// Bytes of texture the decoder read, so a small count of huge textures is separable
    /// from a large count of small ones.
    pub tex_bytes: u64,
    /// Decoded OUTPUT bytes, split by which decode path produced them. The block-wise path
    /// decodes each compressed block once; everything else answers one texel at a time. A
    /// burst that is expensive despite the fast path is a burst of formats the fast path
    /// does not cover, and only this split says which.
    pub tex_out_blockwise: u64,
    pub tex_out_per_texel: u64,
    /// Times a decode went over budget and ran an EVICTION PASS, and how many entries those
    /// passes dropped.
    ///
    /// # This counter used to mean something else, and the old name outlived the change
    /// It was `tex_cache_clears`, and it counted WHOLESALE clears of the decode cache. When
    /// eviction went per-entry the counting site moved with it but the name and the doc did
    /// not, so a healthy LRU under steady pressure - which runs an eviction pass whenever the
    /// budget is touched, by design - reported "2.13 cache clears per frame" and read as the
    /// exact cliff the per-entry rewrite had been done to remove. A stale name on a live
    /// counter is worse than no counter: it does not merely fail to answer, it answers wrongly
    /// and with a number attached.
    ///
    /// **Neither of these is the cliff signal.** A pass that sheds cold entries is the cache
    /// working. What says the working set has outgrown the budget is
    /// [`Self::tex_redecoded_after_evict`].
    pub tex_evict_passes: u64,
    pub tex_evicted: u64,
    /// Textures decoded whose key had been EVICTED earlier in the run - the cache thrashing.
    ///
    /// This is the number the old `tex_cache_clears` was being read as. A cache under healthy
    /// pressure evicts what is not coming back, so this stays near zero however many eviction
    /// passes run; a cache whose budget is below the working set evicts exactly what the next
    /// frame asks for, and then every eviction shows up here one frame later. It separates
    /// "the cache is doing its job" from "the cache is a re-decode loop with extra steps",
    /// which is the distinction a pass count cannot make in either direction.
    pub tex_redecoded_after_evict: u64,
    /// Decodes DROPPED because a newer decode took their slot - the same guest texture with
    /// new contents. Not evictions: the bytes they held are gone from guest memory, so this
    /// is the cache staying the size of what is reachable rather than the size of the run.
    /// A movie is 30 of these a second and they used to be eviction pressure.
    pub tex_superseded: u64,
    /// Draws built, and how many of them ran their fixed-function representation.
    pub draws: u64,
    pub draws_fixed_function: u64,
    /// Bytes of RAW guest vertex stream COPIED for the recompiled path (`d.vertices.clone()`,
    /// once per draw per frame), and bytes of the expanded u32 index buffer built beside it.
    /// Both are O(mesh) per draw and neither is shared between frames, so they are the two
    /// candidates for a `build` that scales with geometry rather than with draw count.
    pub gxp_vertex_bytes: u64,
    pub gxp_index_bytes: u64,
    /// Bytes of default-uniform-buffer (SA bank) copied per draw for the two stages.
    pub gxp_sa_bytes: u64,
    /// Index buffers EXPANDED from the guest topology, and index buffers served from the
    /// expansion cache. `gxp_index_bytes` counts only the expanded ones - a cache hit
    /// allocates nothing.
    pub index_expanded: u64,
    pub index_expand_cached: u64,
    pub index_cache_clears: u64,
}

impl BuildWork {
    /// Fold another tally in. Public so a caller can accumulate PER PRESENT and keep the
    /// worst one apart from the window total.
    pub fn add_pub(&mut self, o: &BuildWork) {
        self.add(o);
    }

    pub(super) fn add(&mut self, o: &BuildWork) {
        self.verts_walked += o.verts_walked;
        self.verts_deferred += o.verts_deferred;
        self.indices_scanned += o.indices_scanned;
        self.tex_decoded += o.tex_decoded;
        self.tex_miss_ms += o.tex_miss_ms;
        self.tex_key_ms += o.tex_key_ms;
        self.tex_cached += o.tex_cached;
        self.tex_set_reused += o.tex_set_reused;
        self.tex_expanded += o.tex_expanded;
        self.tex_expanded_bytes += o.tex_expanded_bytes;
        self.tex_bytes += o.tex_bytes;
        self.tex_out_blockwise += o.tex_out_blockwise;
        self.tex_out_per_texel += o.tex_out_per_texel;
        self.tex_evict_passes += o.tex_evict_passes;
        self.tex_evicted += o.tex_evicted;
        self.tex_redecoded_after_evict += o.tex_redecoded_after_evict;
        self.tex_superseded += o.tex_superseded;
        self.draws += o.draws;
        self.draws_fixed_function += o.draws_fixed_function;
        self.gxp_vertex_bytes += o.gxp_vertex_bytes;
        self.gxp_index_bytes += o.gxp_index_bytes;
        self.gxp_sa_bytes += o.gxp_sa_bytes;
        self.index_expanded += o.index_expanded;
        self.index_expand_cached += o.index_expand_cached;
        self.index_cache_clears += o.index_cache_clears;
    }

    /// One line, per FRAME (the caller divides), naming every unit above.
    pub fn line(&self, frames: u64) -> String {
        let n = frames.max(1) as f64;
        format!(
            "build work/frame: {:.0} draws ({:.0} fixed-function), {:.0} vertices walked \
             (+{:.0} deferred depth-range), {:.0} indices scanned, textures {:.1} built \
             (COSTING {:.2} ms, key {}) / {:.1} cached / {:.1} whole SETS reused over {:.2} MB of guest bytes, {:.1} EXPANDED to RGBA8 \
             ({:.2} MB: {:.2} MB fast-path + {:.2} MB per-texel), \
             {:.2} evict passes dropping {:.1} entries, {:.1} RE-decoded after eviction, \
             {:.1} superseded in place, indices {:.1} expanded \
             / {:.1} cached ({:.2} clears), gxp shares {:.2} MB vertices, copies {:.2} MB \
             indices + {:.2} MB uniforms",
            self.draws as f64 / n,
            self.draws_fixed_function as f64 / n,
            self.verts_walked as f64 / n,
            self.verts_deferred as f64 / n,
            self.indices_scanned as f64 / n,
            self.tex_decoded as f64 / n,
            self.tex_miss_ms / n,
            // NOT TIMED by default, and it says so rather than printing a zero: see
            // `build_timing_on`. A zero here would read as "the key is free".
            if build_timing_on() {
                format!("{:.2} ms", self.tex_key_ms / n)
            } else {
                "not timed (VITARS_PERF=1)".to_string()
            },
            self.tex_cached as f64 / n,
            self.tex_set_reused as f64 / n,
            self.tex_bytes as f64 / n / (1024.0 * 1024.0),
            self.tex_expanded as f64 / n,
            self.tex_expanded_bytes as f64 / n / (1024.0 * 1024.0),
            self.tex_out_blockwise as f64 / n / (1024.0 * 1024.0),
            self.tex_out_per_texel as f64 / n / (1024.0 * 1024.0),
            self.tex_evict_passes as f64 / n,
            self.tex_evicted as f64 / n,
            self.tex_redecoded_after_evict as f64 / n,
            self.tex_superseded as f64 / n,
            self.index_expanded as f64 / n,
            self.index_expand_cached as f64 / n,
            self.index_cache_clears as f64 / n,
            self.gxp_vertex_bytes as f64 / n / (1024.0 * 1024.0),
            self.gxp_index_bytes as f64 / n / (1024.0 * 1024.0),
            self.gxp_sa_bytes as f64 / n / (1024.0 * 1024.0),
        )
    }
}

pub(super) static BUILD_WORK: std::sync::Mutex<BuildWork> = std::sync::Mutex::new(BuildWork {
    verts_walked: 0,
    verts_deferred: 0,
    indices_scanned: 0,
    tex_decoded: 0,
    tex_miss_ms: 0.0,
    tex_key_ms: 0.0,
    tex_cached: 0,
    tex_set_reused: 0,
    tex_expanded: 0,
    tex_expanded_bytes: 0,
    tex_bytes: 0,
    tex_out_blockwise: 0,
    tex_out_per_texel: 0,
    tex_evict_passes: 0,
    tex_evicted: 0,
    tex_redecoded_after_evict: 0,
    tex_superseded: 0,
    draws: 0,
    draws_fixed_function: 0,
    gxp_vertex_bytes: 0,
    gxp_index_bytes: 0,
    gxp_sa_bytes: 0,
    index_expanded: 0,
    index_expand_cached: 0,
    index_cache_clears: 0,
});

/// Take and RESET the accumulated build work. The caller owns the window it divides by.
pub fn take_build_work() -> BuildWork {
    let mut g = BUILD_WORK.lock().unwrap();
    std::mem::take(&mut *g)
}

/// Decoded output bytes per guest `base_format`, for the whole run: RGBA8 on the
/// byte seam, RGBA16F/RG32F (eight bytes a texel) on the wide seams.
///
/// # Why the format, and not just the total
/// The decode volume is the browser's largest single cost, and the obvious next move -
/// hand Vulkan the guest's COMPRESSED bytes instead of expanding them - is only available
/// for some formats. Vulkan has `texture-compression-bc`; it has no PVRTC format at all,
/// and PVRTC is the PowerVR-native family this console's titles are most likely to use.
/// So "replace the decoder with a compressed upload" is worth a session or worth nothing
/// depending entirely on this split, and it is not something to guess from the platform.
///
/// Indexed by base format (the field is 8 bits), so this is a flat array and costs one
/// add per decoded face.
pub(super) static DECODE_BY_FORMAT: std::sync::Mutex<[u64; 256]> = std::sync::Mutex::new([0; 256]);

/// The formats this run decoded, largest first, as `(base_format, output MB)`.
/// Only formats that actually decoded something appear.
pub fn decode_by_format() -> Vec<(u32, f64)> {
    let g = DECODE_BY_FORMAT.lock().unwrap();
    let mut v: Vec<(u32, f64)> = g
        .iter()
        .enumerate()
        .filter(|(_, b)| **b > 0)
        .map(|(f, b)| (f as u32, *b as f64 / (1024.0 * 1024.0)))
        .collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    v
}

/// One line naming what the decoder actually spent its bytes on.
pub fn decode_by_format_line() -> String {
    let v = decode_by_format();
    if v.is_empty() {
        return "texture decode by format: nothing decoded".to_string();
    }
    let total: f64 = v.iter().map(|(_, mb)| mb).sum();
    let parts: Vec<String> = v
        .iter()
        .take(8)
        .map(|(f, mb)| format!("{:#04x} {} {:.1} MB", f, format_family(*f), mb))
        .collect();
    format!(
        "texture decode by format: {total:.1} MB total - {}",
        parts.join(", ")
    )
}

/// Which upload family a base format belongs to, which is the question the split exists to
/// answer: `bc` can be handed to Vulkan compressed, `pvrtc` cannot (no Vulkan format), and
/// `raw` is already uncompressed so there is nothing to hand over.
pub(super) fn format_family(base_format: u32) -> &'static str {
    if crate::pvrtc::Variant::from_base_format(base_format).is_some() {
        return "PVRTC(no Vulkan format)";
    }
    match base_format {
        // CPU-decoded, no passthrough or transcode claims these: ETC1 and the
        // unsigned BC4/BC5 to RGBA8, the signed BC4/BC5 to RGBA16F, whose
        // -1..1 lanes the byte seam cannot hold.
        0x84 => return "ETC1(CPU decode)",
        0x88..=0x8b => return "BC4/BC5(CPU decode)",
        _ => {}
    }
    match block_layout(base_format) {
        Some((bw, _, _)) if bw > 1 => "BC(uploadable)",
        Some(_) => "raw",
        None => "undecodable",
    }
}

/// Why [`RenderSceneBuilder::build`] discarded draws from a captured scene.
///
/// # Why this is reported rather than silent
/// `build` is allowed to drop a captured draw - a line/point topology has no triangles,
/// and a position-only stream has no colour source the fixed-function path can honour.
/// Each drop is individually correct, but the SUM of them is not: a scene where every
/// draw is dropped renders a bare clear colour, which on screen is indistinguishable from
/// "the guest submitted nothing". That ambiguity cost a whole session on one title, where
/// the capture reported `5draws@960x544` every frame and the renderer reported `0 draws`
/// and the two facts sat side by side without either being wrong.
///
/// So a drop reports itself unconditionally, naming the reason - the same rule the
/// recompiler's fixed-function fallback follows.
///
/// # Every drop reports, not just a total one
/// Reporting only the all-dropped case was itself a silent failure: a single discarded draw
/// among hundreds is a missing button fill, a missing decal, a missing glyph - invisible in a
/// summary that says nothing, and indistinguishable from the guest not drawing it. The FIRST
/// drop of each kind now prints regardless of how many survive; a repeat of the same kind is
/// suppressed so a per-frame drop cannot flood the log. `VITARS_STRICT_DRAWS` turns any
/// drop into a hard failure, which is the mode to run when a frame looks wrong.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct DropTally {
    /// Draws in the captured scene.
    total: usize,
    /// Dropped: not a triangle topology (lines/points emit no triangles).
    topology: usize,
    /// Dropped: the vertex stream holds shader-expanded sprite RECORDS, not vertices.
    expanded: usize,
    /// Dropped: position-only geometry - no texcoord and no vertex colour, so the
    /// fixed-function path has no colour source and would paint opaque white.
    colorless: usize,
    /// Of the dropped draws, how many carried the guest's real shaders. These are the
    /// expensive ones to lose: the recompiler could have drawn them exactly.
    with_shaders: usize,
}

impl DropTally {
    pub(super) fn dropped(&self) -> usize {
        self.topology + self.expanded + self.colorless
    }

    /// Report a scene that produced no drawable geometry at all. Returns whether this
    /// tally differs from `last`, so the caller can print on change only.
    pub(super) fn report_if_total(&self, last: &mut Option<DropTally>) {
        if self.total == 0 || self.dropped() < self.total || *last == Some(*self) {
            return;
        }
        *last = Some(*self);
        tracing::warn!(
            target: "vitars::render",
            "render: ALL {} captured draws were dropped - {} non-triangle topology, {} \
             shader-expanded sprite records, {} position-only (no texcoord, no vertex colour); \
             {} of them carried the guest's real shaders. This frame renders as a bare clear \
             colour, which is NOT the same as the guest drawing nothing.",
            self.total, self.topology, self.expanded, self.colorless, self.with_shaders,
        );
    }
}

/// Why one captured draw was discarded, for [`report_drop`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum DropKind {
    Topology,
    Expanded,
    Colorless,
}

impl DropKind {
    pub(super) fn describe(self) -> &'static str {
        match self {
            DropKind::Topology => "not a triangle topology (a line/point list emits no triangles)",
            DropKind::Expanded => {
                "the vertex stream holds shader-expanded sprite RECORDS, not vertices"
            }
            DropKind::Colorless => {
                "position-only geometry: no texcoord and no vertex colour, so the \
                 fixed-function path has no colour source"
            }
        }
    }
}

/// `VITARS_STRICT_DRAWS`: turn any dropped draw into a hard failure instead of a report.
/// Off by default because several drops are legitimate on titles that render correctly (a
/// point-list topology genuinely has no triangles), but a frame that looks wrong should be
/// re-run under this so the FIRST missing draw stops the run at its own draw index rather
/// than being reasoned about from a screenshot.
pub(super) fn strict_draws() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| std::env::var_os("VITARS_STRICT_DRAWS").is_some())
}

/// Report one dropped draw the first time a drop of that kind happens, and panic instead
/// when `VITARS_STRICT_DRAWS` is set.
///
/// Suppressing repeats is what keeps this usable: a draw dropped every frame would otherwise
/// print sixty times a second. The first one carries the information that matters - which
/// draw, why, and whether it had the guest's real shaders attached (a drop that did is one
/// the recompiler could have drawn exactly, so it is the expensive kind to lose).
pub(super) fn report_drop(kind: DropKind, di: usize, d: &Draw, tri_count: usize) {
    // A kind already reported owes nothing - decided BEFORE the strings below are built, which
    // used to happen for every dropped draw of every frame. (Strict mode still panics on the
    // first drop, with its full detail.)
    let strict = strict_draws();
    if !strict {
        use std::sync::Mutex;
        thread_local! {
            static DONE: std::cell::RefCell<Vec<DropKind>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        if DONE.with(|v| v.borrow().contains(&kind)) {
            return;
        }
        static SEEN: Mutex<Vec<DropKind>> = Mutex::new(Vec::new());
        let fresh = {
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let fresh = !seen.contains(&kind);
            if fresh {
                seen.push(kind);
            }
            fresh
        };
        DONE.with(|v| v.borrow_mut().push(kind));
        if !fresh {
            return;
        }
    }
    // The PRIMITIVE and the INDEX COUNT ride the topology drop, and they are not
    // decoration: "not a triangle topology" names a family, and lines, points and packed
    // edge lists are now DRAWN, so a drop that survives is either an edge list whose words
    // REFUSE the packed reading, a shaderless line/point draw, or a draw with too few
    // indices to make one primitive. Without these numbers those are indistinguishable,
    // which cost a re-run.
    // AN EDGE-LIST DROP STILL CARRIES ITS RAW INDICES. The packed-flags encoding was
    // established by exactly this dump (see `PRIM_TRIANGLE_EDGES`); a draw that lands here
    // now is one whose fourth words carry something OTHER than the three flag bits, and its
    // words are the evidence the next reading starts from. Guessing instead would be an
    // approximation, and this project does not ship one
    // ([[vitars-no-approximation-no-omission]]).
    let edges = if d.primitive == PRIM_TRIANGLE_EDGES {
        let n = (d.index_count as usize).min(EDGE_LIST_INDEX_DUMP);
        let vals: Vec<String> = (0..n).map(|i| format!("{:#x}", index_at(d, i))).collect();
        format!(
            " EDGE LIST - the first {n} of {} index words, {}-bit, are [{}]; bits 0x100/0x200/0x400 \
             on these are SceGxmEdgeEnableFlags if they are packed here at all.",
            d.index_count,
            if d.index_format == 0 { 16 } else { 32 },
            vals.join(", ")
        )
    } else {
        String::new()
    };
    let detail = format!(
        "render: DROPPED draw {di} - {}. primitive={:#010x}, indices={}, tris={tri_count}, \
         stride={}, {} attributes, shaders={}. This draw is MISSING from the frame; the \
         guest asked for it.{edges}",
        kind.describe(),
        d.primitive,
        d.index_count,
        d.vertex_stride,
        d.attributes.len(),
        if d.vprog.is_empty() {
            "none"
        } else {
            "yes (the recompiler could draw this)"
        },
    );
    if strict {
        panic!("{detail}\n(VITARS_STRICT_DRAWS is set, so a dropped draw is fatal)");
    }
    tracing::warn!(target: "vitars::render", "{detail}");
}

/// Does anything in this build CONSUME the scene depth range?
///
/// `RenderScene::depth_min`/`depth_scale` are read by exactly two things: the
/// FIXED-FUNCTION MVP pipeline, and the recompiled path under `VITARS_GXP_ZFIX=range`.
/// The default is `ZFix::Clamp`, which writes the guest's own window depth `z/w` and - as
/// its own documentation says - needs no scene statistics at all.
///
/// Measuring the range costs a position decode and a 4x4 transform for every vertex of
/// every opaque draw. On a race frame where every draw is recompiled, that is the largest
/// single item in `build` (measured in the browser: `build` 21.6 ms against 6.6 ms for
/// every Vulkan call of the frame put together) and NOTHING reads the answer.
///
/// Read once, not per scene.
pub(super) fn zfix_consumes_scene_depth_range() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::knobs::var("VITARS_GXP_ZFIX")
            .map(|v| v.trim() == "range")
            .unwrap_or(false)
    })
}

/// Name the first draw that makes a scene measure its depth range, once per run.
///
/// The range costs a position decode and a 4x4 transform for every vertex of every opaque
/// MVP draw in the scene, and exactly one kind of draw reads it: a FIXED-FUNCTION, opaque,
/// MVP one. On a fully-recompiled frame there is none and the walk never runs - measured,
/// a race scene of 690 recompiled draws builds in 1.57 ms, and one that walks costs about
/// eighteen times that per draw.
///
/// So "which draw turned it on" is the difference between a legitimate cost and a whole
/// scene walking for a draw that is dropped or invisible, and it is not something to infer
/// from a frame time. Reported unconditionally, once, for the same reason a fallback is
/// [[vitars-fallback-must-report]].
pub(super) fn report_depth_range_reader(di: usize, d: &Draw) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        // A `tracing` event, not an `eprintln!`: the browser has no stdio, so a report
        // printed that way is invisible on the one engine whose `build` cost raised the
        // question. [[vitars-fallback-must-report]]
        tracing::warn!(
            target: "vitars::render",
            "render: draw {di} is FIXED-FUNCTION, opaque and MVP, so its scene measures the \
             opaque depth range - a per-vertex walk over every opaque MVP draw in that scene. \
             tris={}, stride={}, {} attributes, {} uniform floats, primitive {:#x}. Every other \
             scene of the frame skips the walk.",
            triangle_count(d),
            d.vertex_stride,
            d.attributes.len(),
            d.uniform_bank_floats(),
            d.primitive,
        );
    });
}

/// `VITARS_GXM_TEX_UNWRITTEN=0` - the arm back for reading ANY uniform 4-byte fill as
/// "nothing has been written here", not only zeros. `=prefix` is a second arm back, for
/// sampling that test over a contiguous 4 KB PREFIX instead of a stride across the whole
/// buffer - see `tex_unwritten_samples_prefix_only`. See `guest_bytes_unwritten` for what
/// both buy.
pub(super) fn tex_unwritten_is_any_uniform_fill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::var("VITARS_GXM_TEX_UNWRITTEN").as_deref() != Ok("0"))
}

/// `VITARS_GXM_TEX_UNWRITTEN=prefix` - the arm back for sampling the uniform-fill test over
/// a contiguous 4 KB PREFIX rather than a stride across the whole buffer.
///
/// The same knob as above, a third value, because these are the two halves of one question and
/// an operator comparing them wants one build and one name. The prefix is the OLD answer and
/// the reason it is kept selectable is that the two can only disagree on a texture whose first
/// 4 KB and whose whole extent give different verdicts - which is precisely the population the
/// change is aimed at, so an A/B that cannot isolate it says nothing. See
/// `guest_bytes_unwritten`.
pub(super) fn tex_unwritten_samples_prefix_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::var("VITARS_GXM_TEX_UNWRITTEN").as_deref() == Ok("prefix"))
}

/// Whether every guest word is one uniform fill.
///
/// The strided sample is only a cheap rejection: a
/// real texture differs inside it and costs at most
/// 1024 comparisons. A uniform sample is not proof,
/// because detail between stride points would let a
/// retained surface claim a live guest texture and
/// zero-fill its uncovered bytes, drawing black
/// cut-outs with no refusal. So a uniform sample is
/// verified over every word before the verdict
/// stands; only a truly uniform buffer pays the
/// full scan, and it is the buffer the verdict
/// exists to recognise.
pub(super) fn guest_bytes_unwritten(pixels: &[u8], any_uniform: bool, prefix_only: bool) -> bool {
    const SAMPLE_WORDS: usize = 1024;
    let words = pixels.len() / 4;
    if words == 0 {
        return false;
    }
    let word = |i: usize| &pixels[i * 4..i * 4 + 4];
    let first = word(0);
    if !any_uniform && first != [0, 0, 0, 0] {
        return false;
    }
    let stride = if prefix_only {
        1
    } else {
        (words / SAMPLE_WORDS).max(1)
    };
    let sampled = (0..words)
        .step_by(stride)
        .take(SAMPLE_WORDS)
        .all(|i| word(i) == first);
    sampled && (0..words).all(|i| word(i) == first)
}

#[cfg(test)]
mod unwritten_tests {
    use super::guest_bytes_unwritten;

    #[test]
    fn detail_between_stride_points_is_written() {
        // 1440x408 crossing shape: stride 573, so a
        // detail word off the sample grid must still
        // reject the unwritten verdict.
        let mut pixels = vec![0u8; 1440 * 408 * 4];
        pixels[100 * 4] = 0xff;
        assert!(!guest_bytes_unwritten(&pixels, true, false));
        assert!(!guest_bytes_unwritten(&pixels, false, false));
    }

    #[test]
    fn uniform_poison_and_zero_are_unwritten() {
        let poison: Vec<u8> = [0xfe, 0xca, 0xad, 0xba].repeat(4096);
        assert!(guest_bytes_unwritten(&poison, true, false));
        assert!(!guest_bytes_unwritten(&poison, false, false));
        assert!(guest_bytes_unwritten(&vec![0u8; 4096], false, false));
        assert!(!guest_bytes_unwritten(&[], true, false));
    }
}

/// Budget for the decode cache, in BYTES of decoded RGBA8, before it is cleared wholesale.
///
/// # In bytes, because a count of entries bounded nothing
/// This was a cap of 512 ENTRIES, on the reasoning that "a title's working texture set is
/// far smaller". MEASURED on a mid-race frame of a 705-draw title, it is not: the cache
/// reached the cap and was dumped roughly once every thirty frames, and each dump cost
/// about five hundred re-decodes. Averaged over the perf window that read as **15.7
/// textures decoded per frame against 0.3 on a lighter frame, and it took `build` from
/// 9.7 ms to 166.8 ms in the browser** - a cliff, not a gradient, which is exactly what a
/// wholesale clear produces. The same unit error, on the same kind of cache, is written up
/// in `tex_cache_budget_bytes` in the platform crate; this one was left in the old unit.
///
/// An entry is bounded by what it costs to REBUILD (a decode) and by what it holds (the
/// decoded pixels), and only the second is measurable here, so that is the budget.
/// `VITARS_DECODE_CACHE_MB` overrides. The default was 256 MB, matching the view cache it
/// feeds; it is now 96 MB - see [`decode_cache_budget_bytes`].
/// Report - once per (address, format) - the GUEST PIXEL FORMAT of a scene's colour surface,
/// and say plainly when it is one this renderer cannot reproduce.
///
/// # A wide surface rendered into an 8-bit one clamps, and nothing else says so
/// Every render target here is created in the swapchain's own format, which is 8-bit UNORM.
/// A title that renders its world into an `F16F16F16F16` (or `F11F11F10`, or `U2F10F10F10`)
/// surface is writing HDR values a tone-map pass reads back afterwards - values well above
/// 1.0 are the POINT of such a surface, not an error - and storing them 8-bit clamps every
/// one of them to white. The picture that comes out is not "a bit bright": it is a frame with
/// a large saturated area whose brightness carries no information at all, and every attempt to
/// attribute that to a shader's arithmetic is chasing a clamp that happened after the shader
/// was right.
///
/// `RttTarget` carries no format field, so the renderer has never had this fact available;
/// naming it here is what turns "the frame is washed out" into a measurement.
pub(super) fn report_color_surface_format(c: &crate::capture::ColorSurface) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<(u32, u32)>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g
        .get_or_insert_with(HashSet::new)
        .insert((c.data_addr, c.format))
    {
        return;
    }
    // The `SceGxmColorFormat` base, which is what decides the channel WIDTHS; the low bits are
    // the swizzle and say nothing about range.
    let base = c.format & 0xF180_0000;
    let (name, wide) = match base {
        0x0000_0000 => ("U8U8U8U8", false),
        0x1000_0000 => ("U8U8U8", false),
        0x3000_0000 => ("U5U6U5", false),
        0x4000_0000 => ("U1U5U5U5", false),
        0x5000_0000 => ("U4U4U4U4", false),
        0x6000_0000 => ("U8U3U3U2", false),
        0xF000_0000 => ("F16", true),
        0x0080_0000 => ("F16F16", true),
        0x1080_0000 => ("F32", true),
        0x0100_0000 => ("F16F16F16F16", true),
        0x1100_0000 => ("F32F32", true),
        0x2100_0000 => ("F11F11F10", true),
        0x3100_0000 => ("SE5M9M9M9", true),
        0x4100_0000 => ("U2F10F10F10", true),
        0x6080_0000 => ("U2U10U10U10", false),
        _ => ("(unnamed)", false),
    };
    // THE 64-BIT MEMBERS DO NOT GO THROUGH THE 8-BIT ATTACHMENT AT ALL, and saying they do
    // cost a session. `F16F16F16F16` and `F32F32` match `raw64_color_format`, which renders them
    // as RAW REGISTER PAIRS into an `Rg32Uint` target - a different path, decided before the
    // ordinary one is reached. This warning used to tell every wide format that it was being
    // clamped to 8-bit UNORM, so a blown-white element rendered through the RAW path read as a
    // clamping bug, and the "fix" for it was written, built and measured before the code said
    // otherwise. A diagnostic that names the wrong mechanism is worse than none
    // [[vitars-instrument-failure-imitating-its-subject]].
    let raw64 = matches!(c.format & 0xff80_0000, 0x0100_0000 | 0x1100_0000);
    if wide && raw64 {
        tracing::info!(
            target: "vitars::render",
            "gxm surface: {:#x} ({}x{}) is colour format {:#010x} = {name}, a 64-BIT floating-point target - it is rendered as RAW REGISTER PAIRS into an Rg32Uint attachment (see `raw64_color_format`), NOT through the 8-bit UNORM path, so nothing here clamps it. What reads it back has to decode those words.",
            c.data_addr,
            c.width,
            c.height,
            c.format
        );
    } else if vitars_platform::gpu::float_color_format(c.format) {
        tracing::info!(
            target: "vitars::render",
            "gxm surface: {:#x} ({}x{}) is colour format {:#010x} = {name}, a FLOATING-POINT target - it is rendered into an Rgba16Float attachment (see `float_color_format`), so values above 1.0 survive.",
            c.data_addr,
            c.width,
            c.height,
            c.format
        );
    } else if wide {
        tracing::warn!(
            target: "vitars::render",
            "gxm surface: {:#x} ({}x{}) is colour format {:#010x} = {name}, a FLOATING-POINT target - values above 1.0 are what it exists to hold. We render every target in the swapchain's 8-bit UNORM format, so every such value is CLAMPED to white here and whatever pass tone-maps this surface reads a clamped image.",
            c.data_addr,
            c.width,
            c.height,
            c.format
        );
    } else {
        tracing::info!(
            target: "vitars::render",
            "gxm surface: {:#x} ({}x{}) is colour format {:#010x} = {name}",
            c.data_addr,
            c.width,
            c.height,
            c.format
        );
    }
}

/// The decode cache's byte budget. `VITARS_DECODE_CACHE_MB` overrides it; `=256` is the arm
/// back to the old default.
///
/// # 96 MB: EVERY ENTRY HOLDS ITS BYTES TWICE, AND THE GPU ALREADY HAS A THIRD COPY
/// An entry pins its SOURCE snapshot (the key's identity) and its `GxmTexture`, whose
/// passthrough blocks are a re-packed COPY of those bytes (`passthrough_source`). On the
/// recompiler path the texture is already on the GPU under a content key, so past one frame's
/// working set this cache mostly holds a second and third copy of what a view has. MEASURED on
/// a first-person shooter's level in the desktop browser, heap owner ledger: the run worker held
/// **240 MB** outside every tagged owner and the snapshots 232 MB; with this at 96 (and the
/// snapshot budget at 96) they read 84 and 83 MB, Rust heap live 1,248 -> 940 MB, renderer
/// working set peak 2.71 -> 2.33 GB, `RE-decoded after eviction` 0.0 a frame in the steady
/// window. The one-frame floor (`decode_frame_high`) is unchanged, so no frame re-decodes its own
/// textures; a re-decode is only work, never a different texel - the key folds the source.
pub(super) fn decode_cache_budget_bytes() -> usize {
    static CELL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let base = *CELL.get_or_init(|| {
        crate::knobs::var("VITARS_DECODE_CACHE_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(96)
            * 1024
            * 1024
    });
    // Scaled to the device - see [`crate::knobs::memory_scale`]. The FLOOR at one frame's
    // working set (`decode_frame_high`, applied by the caller) still holds and is what stops a
    // scaled-down budget from re-decoding inside a frame.
    crate::knobs::scale_budget(base)
}

/// Whether PVRTC decodes a whole face at a time (the default) or one texel at a time.
///
/// # Why the slow path is kept reachable
/// `VITARS_PVRTC_DECODE=per-texel` forces every PVRTC texture through [`crate::pvrtc::texel`],
/// the oracle the whole-image pass was written against. The two are supposed to be
/// byte-for-byte identical, so a run that differs only in this knob must render an IDENTICAL
/// frame - which is a falsifier over the title's REAL textures, in their real sizes,
/// addressing modes and sub-modes, rather than over the handful a unit test can construct.
/// That is the same contract, and the same reason, as `VITARS_TEXTURE_CHECK=bytes`.
///
/// It is a diagnostic, not a tuning knob: the slow path is the one that decodes every block
/// eighty times. An unrecognised value PANICS rather than silently picking one.
pub(super) fn pvrtc_whole_image() -> bool {
    static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| match crate::knobs::var("VITARS_PVRTC_DECODE") {
        Ok(s) if s.trim() == "per-texel" => {
            tracing::warn!(
                target: "vitars::render",
                "VITARS_PVRTC_DECODE=per-texel: PVRTC decodes one texel at a time, which \
                 re-decodes every block eighty times. This is the exactness falsifier, not a \
                 setting to run in."
            );
            false
        }
        Ok(s) if s.trim() == "whole-image" || s.trim().is_empty() => true,
        Ok(s) => panic!(
            "VITARS_PVRTC_DECODE={s:?} is not a mode - use `whole-image` (default) or \
             `per-texel`"
        ),
        Err(_) => true,
    })
}

/// Cap on the expanded-index cache, in ENTRIES. Same contract as `DECODE_CACHE_CAP`: the key
/// is a content fingerprint, so clearing wholesale costs a re-expansion and never
/// correctness. Larger than the decode cap because an entry is one mesh's indices rather
/// than a decoded image, and a scene can carry hundreds of distinct meshes.
pub(super) const INDEX_CACHE_CAP: usize = 4096;

/// Cap on the remembered-evicted key set (`RenderSceneBuilder::decode_evicted`), in ENTRIES.
/// Eight bytes each, so this is a fraction of a megabyte, and it is a DIAGNOSTIC bound: past it
/// the thrash count under-reports rather than the set growing with the run.
pub(super) const EVICTED_KEYS_CAP: usize = 1 << 16;

impl Default for RenderSceneBuilder {
    fn default() -> Self {
        RenderSceneBuilder::new()
    }
}

impl RenderSceneBuilder {
    pub fn new() -> Self {
        RenderSceneBuilder {
            gxp_only: crate::knobs::flag("VITARS_GXP_LIVE")
                && !crate::knobs::flag("VITARS_GXP_ALLOW_FIXED_FUNCTION"),
            decode_cache: Default::default(),
            decode_slots: Default::default(),
            decode_cache_bytes: 0,
            decode_used: Default::default(),
            decode_epoch: 0,
            gxp_tex_sets: Default::default(),
            gxp_attr_sets: Default::default(),
            decode_frame_high: 0,
            decode_frame_bytes: 0,
            decode_evicted: Default::default(),
            encode_deferred: Vec::new(),
            last_empty: None,
            index_cache: Default::default(),
            silent_state: Default::default(),
        }
    }

    /// Start a new FRAME's worth of scene building.
    ///
    /// A frame is many scenes ([[vitars-a-frame-is-many-scenes]]), so the builder cannot see
    /// the boundary on its own - and the boundary is exactly what the texture cache needs, for
    /// two things: which entries are in use right now (and so un-evictable), and how big one
    /// frame's working set really is. Both engines call this immediately before building the
    /// frame's scenes; a caller that forgets simply never bumps the epoch, which leaves every
    /// entry looking in-use and the cache growing to the whole run, so it is a loud kind of
    /// wrong rather than a silent one.
    pub fn begin_frame(&mut self) {
        // Take the finished frame's working set BEFORE resetting, so the floor is only ever
        // set by a COMPLETE frame.
        //
        // It RELAXES rather than ratcheting: a plain running maximum would let one heavy
        // loading frame pin the budget for the rest of the run, which is how a cache that was
        // supposed to adapt turns into an unbounded one. Decaying by 1/16 a frame means a
        // floor set by a burst is forgotten within a second of gameplay, while a working set
        // that is genuinely this size re-asserts it on every frame and never decays at all.
        self.decode_frame_high = self
            .decode_frame_bytes
            .max(self.decode_frame_high - self.decode_frame_high / 16);
        self.decode_frame_bytes = 0;
        self.decode_epoch = self.decode_epoch.wrapping_add(1);
        reset_inline_encode_budget();
        // AND HAND A FEW DEFERRED ENCODES BACK TO THE NEW FRAME'S BUDGET.
        //
        // Dropping the cache entry is the whole mechanism: the next draw that binds the texture
        // misses, rebuilds it, and this time asks a budget that has not been spent. Bounded to a
        // handful a frame so the repair is itself spread out - the defect being repaired is a
        // burst of encodes in one frame, and repairing it with a burst of encodes in one frame
        // would be the same stall under another name.
        // ONE. Two was measured and it is worse: the budget is checked BEFORE an encode, not
        // during, so a frame can always run one encode however long it takes - two retries a
        // frame therefore buy two of them back to back. 226.8 ms -> 45.6 with two, and the only
        // thing left in that 45.6 is a SINGLE large encode. Bounding that wants the resumable
        // encode `transcoded_source` already names, not a smaller retry count.
        const ENCODE_RETRIES_PER_FRAME: usize = 1;
        for _ in 0..ENCODE_RETRIES_PER_FRAME {
            let Some(key) = self.encode_deferred.pop() else {
                break;
            };
            if self.decode_cache.remove(&key).is_some() {
                let bytes = self.decode_used.remove(&key).map_or(0, |(_, b)| b);
                self.decode_cache_bytes = self.decode_cache_bytes.saturating_sub(bytes);
            }
        }
        // THE PER-SET CACHE IS AGED, NOT CLEARED, AND THE REASON IT USED TO BE CLEARED IS
        // STILL THE REASON IT IS BOUNDED.
        //
        // A `GxpTexSet` holds `GxmTexture`s, and a `GxmTexture` holds its PIXELS, so an entry
        // nothing draws any more is an unbudgeted second copy of a texture in a wasm heap that
        // can never hand a page back. Clearing every frame bounded that absolutely - and made
        // the cache answer only WITHIN a frame, so a steady gameplay frame re-derived the lot:
        // MEASURED on a baseball title, **314 of 536 draws missed** and the derivation is 2.6%
        // of the busy worker thread, all of it re-deriving lists that were byte-identical to
        // the previous frame's.
        //
        // A hit is exact across frames for two reasons together (see `gxp_textures`): the
        // capture's binding list is compared by POINTER, and the capture rebuilds that list the
        // moment any bound texture's bytes change; and every decode the list was built from
        // must still be in `decode_used`, which is where eviction removes it. So an entry can
        // only survive while `decode_cache` is holding those same pixels anyway.
        //
        // What is left is the entry nothing asks about again: its src pointer is never
        // presented, so nothing refuses it, and it would sit on its pixels to the cap. That is
        // what this ages out - a set unused for a handful of frames is dropped, which puts the
        // extra residency at "a few frames of the working set" rather than "2,048 sets".
        const GXP_SET_KEEP_FRAMES: u64 = 4;
        let epoch = self.decode_epoch;
        if build_fastpath() {
            self.gxp_tex_sets
                .retain(|_, e| epoch.wrapping_sub(e.used) < GXP_SET_KEEP_FRAMES);
        } else {
            self.gxp_tex_sets.clear();
        }
        // The attribute lists carry no pixels, only a handful of `u16`s per attribute, so they
        // are kept unconditionally - they are a function of the vertex PROGRAM and are the same
        // every frame.
    }

    /// A bound texture's own LOD bias in mip levels: control word 0's 6-bit `lod_bias`, an
    /// unsigned value offset by 31 with three fractional bits - `(raw - 31) / 8`, so raw 31 is no
    /// bias and the range is -3.875..=+4.0. A `LINEAR_STRIDED` texture has no bias: those bits are
    /// part of its stride.
    pub(crate) fn texture_lod_bias_levels(t: &BoundTexture) -> f32 {
        const TYPE_LINEAR_STRIDED: u32 = 6;
        if t.tex_type == TYPE_LINEAR_STRIDED {
            return 0.0;
        }
        (t.lod_bias as f32 - 31.0) / 8.0
    }

    /// The recompiler's `GxpTex` list for a captured binding set, derived once per frame per
    /// set. See [`RenderSceneBuilder::gxp_tex_sets`] for why once per frame is exactly what the
    /// per-draw derivation did.
    pub(super) fn gxp_textures(
        &mut self,
        src: &Arc<[BoundTexture]>,
        work: &mut BuildWork,
    ) -> Arc<[vitars_platform::gpu::GxpTex]> {
        if src.is_empty() {
            return Arc::from(&[][..]);
        }
        let key = (Arc::as_ptr(src) as *const BoundTexture as usize, src.len());
        let epoch = self.decode_epoch;
        // A HIT IS EXACT ACROSS FRAMES, AND IT TAKES TWO TESTS TO BE SO.
        //
        //  * THE POINTER, compared against the held source rather than trusted on its own: a
        //    freed list whose address was handed to a different one cannot answer here. It is
        //    also the CONTENT test - the capture proves every bound texture's bytes per scene
        //    and builds a FRESH list the moment one of them differs
        //    (`TextureSnapshots::set_validated`), so the same `Arc` means the same texels.
        //  * EVERY DECODE STILL BEING CACHED. `decode_used` is where eviction removes a key,
        //    so a key that is gone from it is one whose `GxmTexture` this entry is now the only
        //    holder of - a stale view of a texture the budget has already shed. The probe that
        //    asks is the same probe a fresh derivation would do to STAMP the decode as used by
        //    this frame, which the cross-frame hit still owes: `decode_frame_high` is the
        //    working-set floor under the cache's own budget, and a frame that drew everything
        //    without stamping anything would collapse it.
        if let Some(e) = self.gxp_tex_sets.get(&key)
            && Arc::ptr_eq(&e.src, src)
            && e.used == epoch
        {
            // Already stamped this frame; the decodes are live by construction.
            work.tex_set_reused += 1;
            return e.out.clone();
        }
        if let Some(e) = self.gxp_tex_sets.get(&key)
            && Arc::ptr_eq(&e.src, src)
        {
            // Taken out and put back: the stamp below needs `self` mutably while the key list
            // is borrowed, and the list is a few `u64`s rather than something worth cloning.
            let held =
                std::mem::take(&mut self.gxp_tex_sets.get_mut(&key).expect("just probed").keys);
            let all_live = held.iter().all(|k| self.stamp_decode_used(*k));
            if let Some(e) = self.gxp_tex_sets.get_mut(&key) {
                e.keys = held;
                if all_live {
                    e.used = epoch;
                    work.tex_set_reused += 1;
                    return e.out.clone();
                }
            }
            // A decode this list was built from is gone. The entry is dead and holding pixels;
            // drop it rather than leaving it to be aged out.
            self.gxp_tex_sets.remove(&key);
        }
        let mut keys: Vec<u64> = Vec::with_capacity(src.len());
        let out: Arc<[vitars_platform::gpu::GxpTex]> = src
            .iter()
            .map(|t| {
                keys.push(tex_key(t));
                vitars_platform::gpu::GxpTex {
                    unit: t.unit as u8,
                    tex: self.texture(t, work),
                    lod_bias: Self::texture_lod_bias_levels(t),
                }
            })
            .collect();
        if self.gxp_tex_sets.len() >= GXP_SET_CACHE_CAP {
            self.gxp_tex_sets.clear();
        }
        self.gxp_tex_sets.insert(
            key,
            GxpTexSet {
                src: src.clone(),
                out: out.clone(),
                keys: keys.into_boxed_slice(),
                used: epoch,
            },
        );
        out
    }

    /// Mark the decode at `key` as used by the frame being built, exactly as [`Self::texture`]'s
    /// cached path does, and say whether it is STILL CACHED.
    ///
    /// `false` means the key is not in `decode_used` at all, which is where eviction removes
    /// it - so any derived list built from that decode is stale. See [`Self::gxp_textures`].
    pub(super) fn stamp_decode_used(&mut self, key: u64) -> bool {
        let epoch = self.decode_epoch;
        let Some(slot) = self.decode_used.get_mut(&key) else {
            return false;
        };
        let (used, bytes) = *slot;
        *slot = (epoch, bytes);
        if used != epoch {
            self.decode_frame_bytes += bytes;
        }
        true
    }

    /// The recompiler's `GxpAttr` list for a vertex program's attributes, derived once per
    /// distinct attribute list. See [`RenderSceneBuilder::gxp_attr_sets`].
    pub(super) fn gxp_attributes(
        &mut self,
        src: &Arc<[crate::capture::VertexAttribute]>,
    ) -> Arc<[vitars_platform::gpu::GxpAttr]> {
        if src.is_empty() {
            return Arc::from(&[][..]);
        }
        let key = (
            Arc::as_ptr(src) as *const crate::capture::VertexAttribute as usize,
            src.len(),
        );
        if let Some(e) = self.gxp_attr_sets.get(&key)
            && Arc::ptr_eq(&e.src, src)
        {
            return e.out.clone();
        }
        let out: Arc<[vitars_platform::gpu::GxpAttr]> = src
            .iter()
            .map(|a| vitars_platform::gpu::GxpAttr {
                reg_index: a.reg_index,
                offset: a.offset,
                gxm_format: a.format,
                components: a.component_count,
            })
            .collect();
        if self.gxp_attr_sets.len() >= GXP_SET_CACHE_CAP {
            self.gxp_attr_sets.clear();
        }
        self.gxp_attr_sets.insert(
            key,
            GxpAttrSet {
                src: src.clone(),
                out: out.clone(),
            },
        );
        out
    }

    /// Decode (or reuse a cached) GPU-ready texture for `t`.
    pub(super) fn texture(&mut self, t: &BoundTexture, work: &mut BuildWork) -> GxmTexture {
        // See `build_timing_on`: the key half of this is the instrument, it runs once per
        // bound texture, and in the browser it cost more than the work it was timing.
        let timed = build_timing_on();
        let t_key = if timed { build_now() } else { 0.0 };
        let key = tex_key(t);
        if timed {
            work.tex_key_ms += build_now() - t_key;
        }
        if let Some((g, _)) = self.decode_cache.get(&key) {
            work.tex_cached += 1;
            let g = g.clone();
            // The price recorded when this entry was inserted, NOT a fresh one: `decode_cache_
            // bytes` was incremented by that number and eviction subtracts it, so re-pricing an
            // entry here would drift the running total against the entries it is meant to
            // describe. Falls back to the shape estimate only for an entry with no record.
            //
            // READ AND RE-STAMPED IN ONE MAP LOOKUP. This was a `get` followed by
            // `touch_decode`'s `insert` - two probes of the same key, on a path taken once per
            // bound texture per draw (4,632 times a presented frame on a race). Same
            // arithmetic, same counters, one hash.
            let epoch = self.decode_epoch;
            let (cost, first_this_frame) = match self.decode_used.entry(key) {
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    let (used, bytes) = *e.get();
                    e.insert((epoch, bytes));
                    (bytes, used != epoch)
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    let bytes = predicted_texture_bytes(
                        g.width,
                        g.height,
                        g.faces,
                        g.texel,
                        g.compressed.as_ref(),
                        g.guest_mips.as_ref().map_or(1, |m| m.levels),
                    );
                    e.insert((epoch, bytes));
                    (bytes, true)
                }
            };
            if first_this_frame {
                self.decode_frame_bytes += cost;
            }
            return g;
        }
        work.tex_decoded += 1;
        // THE MISS CLOCK STARTS HERE, NOT ABOVE THE CACHE PROBE. It used to be read before
        // the lookup, so every HIT paid for a stopwatch whose only reader is this path. The
        // probe it no longer spans is a single map get; what `tex_miss_ms` is for - the decode,
        // the encode and the eviction pass - is all below.
        let t_miss = build_now();
        // The miss path's own cost, charged at every exit below through `charge_miss`.
        // Was this key here before and thrown out? That, and not the number of eviction passes,
        // is what says the budget is under the working set - see `tex_redecoded_after_evict`.
        // Removed on the way past, so one eviction can only ever be blamed once.
        if self.decode_evicted.remove(&key) {
            work.tex_redecoded_after_evict += 1;
        }
        work.tex_bytes += t.pixels.len() as u64;
        let (width, height, texel) = decoded_texture_shape(t);
        // THE COMPRESSED HANDOVER IS DECIDED BEFORE THE DECODE, BECAUSE IT DECIDES THE DECODE.
        //
        // This used to sit below, after an unconditional expansion to RGBA8, on the argument that
        // "whether the device can take blocks at all is not knowable here". It is: the adapter's
        // family is published (`gpu::block_family`) and `compressed_source` already gates on it.
        // What was not knowable was the ORDER - and getting it wrong meant every texture the GPU
        // was about to take as blocks was decoded first and the decode thrown away.
        let compressed = compressed_source(t, None);
        // Refused only because the FRAME had no encode budget left: remember it, so a later
        // frame can drop it from the cache and let the next bind encode it. See
        // `encode_deferred` - without this the deferral is permanent.
        if take_encode_refused_for_budget() {
            self.encode_deferred.push(key);
        }
        // Read before `compressed` is moved into the struct below, and read for the reason the
        // `raw` field explains: it is the test for "nothing else claimed this texture".
        let has_compressed = compressed.is_some();
        // What this entry will actually HOLD, priced without forcing the decode - see
        // [`resident_texture_bytes`].
        let cost = predicted_texture_bytes(
            width,
            height,
            t.faces.max(1),
            texel,
            compressed.as_ref(),
            t.levels.min(t.declared_levels),
        );
        self.decode_cache_bytes += cost;
        // The budget, floored at ONE FRAME's working set - see `decode_frame_high`. Eviction
        // is per entry and never takes something this frame has already decoded, because that
        // is precisely the entry the rest of the frame is about to ask for again.
        let budget = decode_cache_budget_bytes().max(self.decode_frame_high);
        if self.decode_cache_bytes >= budget {
            let epoch = self.decode_epoch;
            // Oldest first, so steady pressure sheds what has gone longest unused rather than
            // whatever the hash order yields.
            let mut stale: Vec<(u64, u64)> = self
                .decode_used
                .iter()
                .filter(|(_, (used, _))| *used != epoch)
                .map(|(k, (used, _))| (*k, *used))
                .collect();
            stale.sort_by_key(|(_, used)| *used);
            let mut evicted = 0usize;
            for (k, _) in stale {
                if self.decode_cache_bytes < budget {
                    break;
                }
                if self.decode_cache.remove(&k).is_some() {
                    let bytes = self.decode_used.remove(&k).map_or(0, |(_, b)| b);
                    self.decode_cache_bytes = self.decode_cache_bytes.saturating_sub(bytes);
                    // Bounded, and bounded by DROPPING rather than by clearing: this set exists
                    // only to attribute a later re-decode, so forgetting an old eviction costs
                    // an under-count of thrash and nothing else. Clearing it wholesale on a cap
                    // would be the same failure shape the cache itself was rewritten to remove.
                    if self.decode_evicted.len() < EVICTED_KEYS_CAP {
                        self.decode_evicted.insert(k);
                    }
                    evicted += 1;
                }
            }
            if evicted > 0 {
                work.tex_evict_passes += 1;
                work.tex_evicted += evicted as u64;
            }
            // If nothing was evictable every entry belongs to this frame, and the frame has to
            // finish. The floor above means that state lasts exactly one frame: the next
            // `begin_frame` records this working set and the budget rises to meet it.
        }
        // Carry both filters: GXM sets minification and magnification independently.
        let min_filter_linear = t.min_filter == 1;
        let mag_filter_linear = t.mag_filter == 1;
        // EVERY TEXTURE IS BUILT AT THE GUEST'S OWN RESOLUTION. THERE IS NO OTHER OPTION.
        //
        // A previous version of this served a REDUCED-resolution version of a texture while a
        // full one was encoded over later frames, so that a screen transition would not freeze.
        // The reduced version is what a player sees, and on the device it never got past
        // 128 texels on a side - a 2048x2048 atlas rendered at one sixteenth of its resolution
        // per axis. That is not a trade this emulator gets to make. Whatever it costs, the
        // picture is the one the guest asked for.
        //
        // The freeze it was avoiding is real and is dealt with where it belongs: by not doing
        // an unaffordable encode at all (see `transcoded_source`), never by showing something
        // else in the meantime.
        //
        // AND THE DECODE ITSELF IS DEFERRED TO ITS FIRST READER. See [`Texels`]: the
        // recompiled path never reads these bytes for a texture it takes compressed, so for that
        // texture this closure is built and never run. Everything that does read them - the
        // software rasterizer, the fixed-function upload, the vertex-texture clip probe - gets
        // exactly the bytes the eager decode produced, at its own expense.
        let src = t.clone();
        let g = GxmTexture {
            // THE RENDERER'S KEY IS THE UPLOAD'S IDENTITY, NOT THE DECODE'S.
            //
            // This was `key` - the DECODE cache's key - and the renderer's view cache is keyed
            // on it. `tex_key` folds everything about the guest texture and NOTHING about what
            // is handed to the GPU, so an RGBA8 upload and a compressed upload of the same
            // guest texture are the same key. That is exactly the pair the encode budget
            // creates: a texture whose encode is deferred is cached as RGBA8, `begin_frame`
            // drops the decode entry so a later frame encodes it, the rebuild produces the
            // blocks - and the view cache HITS on the same key and goes on binding the RGBA8
            // texture for as long as the entry lives. The retry did its work and nothing
            // downstream could take it.
            //
            // MEASURED on a fighting title's desktop run: the retained figure and the sum of
            // the entries' own recorded prices disagreed by 33 MB of 309, which is this pair -
            // the cache holding an RGBA8 texture while every counter re-priced it as the
            // compressed one it never uploaded. An ADDRESS IS NOT AN IDENTITY, and neither is
            // a decode key [[vitars-an-address-is-not-an-identity]].
            //
            // Folded here rather than in `tex_key` because the decode cache is probed BEFORE
            // `compressed_source` runs - it is what decides whether to run it at all - so the
            // compression cannot be part of that key without asking the question twice.
            key: upload_key(key, compressed.as_ref()),
            data_addr: t.data_addr,
            row_bytes: t.stride,
            width,
            height,
            faces: t.faces.max(1),
            rgba: vitars_platform::gpu::Texels::lazy_with_id(key, move || {
                // The per-format byte tallies are charged HERE, where the work happens, rather
                // than to the `BuildWork` of whichever scene happened to capture the texture -
                // by the time this runs that scene is long finished. `DECODE_BY_FORMAT` was
                // always a process-wide tally for the same reason.
                let mut w = BuildWork::default();
                let (_, _, rgba, _) = decode_texture_rgba8_counted(&src, &mut w);
                w.tex_expanded += 1;
                w.tex_expanded_bytes += rgba.len() as u64;
                BUILD_WORK.lock().unwrap_or_else(|e| e.into_inner()).add(&w);
                rgba
            }),
            texel,
            // The guest's own planes for a video frame, so the uploader can convert on the
            // GPU instead of expanding to RGBA here. `rgba` above is still built lazily and
            // is still the fallback - see `GxmTexture::planar_yuv`.
            planar_yuv: (t.base_format == YUV420P2).then(|| {
                vitars_platform::gpu::PlanarYuvSource {
                    width: t.width,
                    height: t.height,
                    luma_stride: align_up_to(t.width, 8),
                    chroma_stride: align_up_to(t.width.div_ceil(2), 8) * 2,
                    chroma_offset: align_up_to(t.width, 8) * t.height,
                    swap_chroma: (t.swizzle >> 12) & 1 != 0,
                    profile: t.yuv_profile,
                    data: t.pixels.clone(),
                }
            }),
            // The guest's own mip DECLARATION, so the uploader can read it rather than assume
            // a chain - see `GxmTexture::levels`. Not `t.levels`: that is how much of the
            // chain the snapshot holds, which a short read can cut to level 0.
            levels: t.declared_levels,
            mip_filter: t.mip_filter,
            base_format: t.base_format,
            swizzle: t.swizzle,
            // BOUNDED, AND THE BOUND IS THE POINT. This runs for every texture of every
            // draw, and an unbounded `all(|b| *b == 0)` is the per-frame byte scan this
            // renderer spent real effort deleting: the short circuit makes a texture with a
            // non-zero first byte free, but a large mostly-transparent one is walked to its
            // end, every draw. MEASURED as a phase shift on a golf title's late frames when it
            // was unbounded - the arms rendered the same content at different animation phases
            // [[vitars-inline-ab-moves-the-animation-phase]].
            //
            // 4 KB of SAMPLE is as good a witness as 4 MB for the question actually being
            // asked: a live render target's guest memory is empty EVERYWHERE, not just past
            // some offset (see `GxmTexture::guest_bytes_unwritten`). What that sentence does
            // NOT license is taking those 4 KB off the FRONT - see the strided sample below
            // for the buffer that argument let through.
            // A BUFFER NOTHING HAS WRITTEN IS NOT ONLY A BUFFER OF ZEROS. A retail title
            // fills a fresh allocation with its OWN poison - a baseball title uses `0xBAADCAFE` - and
            // such a buffer is exactly as empty as one of zeros. A test for zero alone calls
            // it real data, REFUSES the render-target alias, and the draw then samples the
            // poison: MEASURED as the three flat salmon video boards in that title's stadium,
            // which are `0xBAADCAFE` with the scene's lighting on it.
            //
            // The test is ONE REPEATED 4-BYTE WORD over the same bounded sample, which is what
            // an allocator fill and a zero fill both are, and which no real texture is.
            //
            // AND THE SAMPLE IS SPREAD OVER THE WHOLE BUFFER, NOT TAKEN OFF THE FRONT.
            //
            // The bound used to be a contiguous 4 KB PREFIX, on the argument quoted above that
            // "a live render target's guest memory is empty EVERYWHERE, not just past some
            // offset". That argument is sound for the buffer this test is trying to RECOGNISE
            // and unsound for the ones it has to REJECT: a prefix is decided by whatever the
            // guest happens to have put in the first 4 KB, and a 512x1024 RGBA surface is 2 MB,
            // so a prefix reads 0.2% of it and 99.8% of the buffer never votes. MEASURED on a
            // baseball title: with the uniform-word test armed, three stadium boards still came
            // back flat `(255,229,198)` - the `0xBAADCAFE` poison - because the alias was
            // REFUSED on the strength of a non-uniform first 4 KB over a buffer that is poison
            // from there to its end.
            //
            // Sampling the SAME NUMBER OF WORDS at a stride costs the same reads and asks the
            // question of the whole buffer. It is also strictly harder to fool in the other
            // direction: a real texture now has to be uniform across its entire extent to be
            // called unwritten, where before it only had to be uniform across its first rows -
            // which is exactly the shape of a real texture that opens with a run of flat
            // background. The cost bound that motivated the prefix is untouched: this reads at
            // most `SAMPLE_WORDS` words however large the texture is, so the unbounded per-draw
            // byte scan that moved a golf title's animation phase does not come back
            // [[vitars-inline-ab-moves-the-animation-phase]].
            guest_bytes_unwritten: guest_bytes_unwritten(
                &t.pixels,
                tex_unwritten_is_any_uniform_fill(),
                tex_unwritten_samples_prefix_only(),
            ),
            min_filter_linear,
            mag_filter_linear,
            addr_mode_u: t.u_addr_mode,
            addr_mode_v: t.v_addr_mode,
            lod_min: t.lod_min,
            // Gamma is a byte spelling: a wide seam's
            // lanes are linear values already, and an
            // sRGB view of them would darken what the
            // widening kept.
            gamma: t.gamma != 0 && texel == vitars_platform::gpu::TexelSeam::Rgba8,
            compressed,
            // The guest's own bytes for a texture whose decode is a permutation, so the
            // uploader can do it on the GPU instead of expanding it here. `rgba` above is still
            // built lazily and is still the fallback.
            // ONLY WHEN NOTHING ELSE CLAIMED THE TEXTURE, and the order is load-bearing:
            // the uploader tries `raw` BEFORE the compressed paths, so offering a block plan
            // for a texture the passthrough could take verbatim, or the GPU transcoder could
            // turn into ETC2 under budget pressure, would preempt both with a strictly worse
            // answer. `compressed` being `None` is exactly the statement "this one is going to
            // be decoded to RGBA8" - so this decides only WHERE that happens.
            raw: raw_source(t).or_else(|| {
                if has_compressed {
                    None
                } else {
                    block_source(t)
                }
            }),
            guest_mips: guest_mips(t, key),
        };
        // THE PREVIOUS DECODE OF THIS SAME GUEST TEXTURE IS DROPPED HERE, and the choice
        // between dropping it and merely marking it for eviction was MEASURED, both ways, on
        // the same screen of the same title with a movie playing:
        //
        // | policy | evict passes/frame | re-decoded after evict | GPU uploads/frame |
        // |---|---|---|---|
        // | neither (the budget finds it) | 1.05 | 0.0 | 2.8 (2.17 MB) |
        // | marked, evicted first | 1.73 | 0.6 | 2.9 (2.22 MB) |
        // | DROPPED here | **0.00** | **0.0** | **0.6 (0.51 MB)** |
        //
        // Marking does not free the bytes, so the budget is still met every frame and an
        // eviction pass still runs - and an eviction invalidates the GPU-side entry keyed on
        // this decode, which is why upload traffic tracks it. Dropping keeps the cache the
        // size of what the guest can still ask for, and the eviction pass stops running at
        // all. The re-decode column is what says the "content comes back" worry does not
        // happen HERE, on the CPU side; the same experiment on the GPU-side view cache says
        // the opposite, and that cache marks instead (see `GxpLive::view_dead`).
        if let Some(stale) = self.decode_slots.insert(tex_slot_key(t), key)
            && stale != key
            && self.decode_cache.remove(&stale).is_some()
        {
            let bytes = self.decode_used.remove(&stale).map_or(0, |(_, b)| b);
            self.decode_cache_bytes = self.decode_cache_bytes.saturating_sub(bytes);
            work.tex_superseded += 1;
        }
        self.decode_cache.insert(key, (g.clone(), t.pixels.clone()));
        self.touch_decode(key, cost);
        // The miss path's whole cost. The cached path returns above without charging it, so
        // this figure is per BUILD and divides straight by `tex_decoded`.
        work.tex_miss_ms += build_now() - t_miss;
        g
    }

    /// Mark a decoded texture as used by the frame being built, and count it toward that
    /// frame's working set the FIRST time this frame touches it.
    ///
    /// Counting per lookup rather than per texture would inflate the learned floor by the
    /// number of draws that sample it - a shadow map bound by two hundred draws is two hundred
    /// lookups and one texture - which would then raise the budget to something the frame
    /// never actually needed resident.
    pub(super) fn touch_decode(&mut self, key: u64, bytes: usize) {
        let epoch = self.decode_epoch;
        let first_this_frame = match self.decode_used.insert(key, (epoch, bytes)) {
            Some((used, _)) => used != epoch,
            None => true,
        };
        if first_this_frame {
            self.decode_frame_bytes += bytes;
        }
    }

    /// Reduce a captured scene to general draws. Each triangle-list draw is decoded
    /// into the canonical vertex layout (position, uv already divided by the draw's uv
    /// scale, color) with a triangle-LIST 32-bit index buffer, and its texture (if it
    /// samples one) decoded to linear RGBA8. Triangle list/strip/fan are all supported and
    /// expanded to a flat list (the GPU pipeline is TriangleList topology); non-triangle
    /// topologies (lines/points) are skipped, matching the software rasterizer. Getting
    /// strips right is essential: a real 3D title emits the overwhelming majority of its
    /// world/vehicle meshes as triangle STRIPS, so dropping them (as an earlier
    /// list-only build did) rendered the whole 3D world black while the 2D UI still showed.
    pub fn build(&mut self, scene: &Scene) -> RenderScene {
        // What this scene made `build` DO, folded into the process-wide tally at the end.
        // See [`BuildWork`]: the browser has no clock inside `build`, so the count IS the
        // measurement.
        let mut work = BuildWork::default();
        let mut draws = Vec::with_capacity(scene.draws.len());
        // Visible opaque depth range (post-divide c.z/c.w), accumulated across draws for
        // the GPU's linear depth normalization.
        let mut dmin = f32::INFINITY;
        let mut dmax = f32::NEG_INFINITY;
        // Diagnostic: VITARS_DRAW_STATS also reports each opaque draw's own visible depth
        // span, which is what the GPU's normalization has to keep separable.
        let stats = draw_stats();
        // Will ANY draw of this scene read `depth_min`/`depth_scale`? Only a draw that is
        // rendered FIXED-FUNCTION *and* opaque *and* MVP does, or - for every draw - the
        // recompiled path under `ZFix::Range`.
        //
        // That question cannot be answered before the draws are interpreted (opaque and MVP
        // both come out of `interpret_draw`, and calling it twice would cost more than the
        // walk saves), so the range is measured in TWO passes. The main loop below walks a
        // draw's vertices only when its own fixed-function representation needs them; every
        // OTHER opaque MVP draw is remembered in `deferred` and walked afterwards, and only
        // if a reader actually turned up. The range is still a property of the whole scene -
        // every opaque MVP draw contributes exactly as before, whatever pass measures it -
        // and `min`/`max` do not care what order they see their inputs in, so the result is
        // bit-identical.
        //
        // On a frame where every draw is recompiled - which is every frame of every title
        // now - the second pass never runs at all. The earlier gate asked only whether ANY
        // draw was fixed-function, and a race scene has TWO draws with no shader payload out
        // of 461 (2D overlays, which are neither opaque nor MVP and so read nothing), so it
        // forced the walk on for the whole scene.
        let zfix_range = zfix_consumes_scene_depth_range();
        // Opaque MVP draws whose contribution the main loop did NOT measure, as
        // (draw index, layout, model-view-projection).
        let mut deferred: Vec<(usize, Layout, [f32; 16])> = Vec::new();
        // Has a reader turned up? `ZFix::Range` makes every recompiled draw one.
        let mut range_has_reader = zfix_range;
        let mut tally = DropTally {
            total: scene.draws.len(),
            ..Default::default()
        };
        for (di, d) in scene.draws.iter().enumerate() {
            // A list emits idx/3 triangles; a strip or fan emits idx-2.
            let tri_count = triangle_count(d);
            // A LINE OR POINT LIST IS NOT A DRAW THIS RENDERER GETS TO SKIP.
            //
            // It emits no triangles, so the software rasteriser and the fixed-function
            // packing genuinely have nothing to do with it - but the RECOMPILED path draws
            // it exactly, with the guest's own shaders, once the pipeline is given the
            // matching topology (`gpu::gxm_topology`). Dropping it here is what made one
            // retail title report, every frame, `DROPPED draw N - not a triangle topology
            // ... shaders=yes (the recompiler could draw this)` - a draw the guest asked
            // for, that this renderer had everything it needed to produce, missing from the
            // frame and saying so in its own log.
            //
            // A line or point list with NO shader payload is still dropped: there is no
            // second path for it and the report is the honest answer.
            let direct = direct_topology_stride(d.primitive)
                .filter(|&n| !d.vprog.is_empty() && d.index_count as usize >= n);
            // An edge list draws by the same recompiled-only rule as lines and points, but
            // only under the encoding its own index words confirm - see
            // `PRIM_TRIANGLE_EDGES`. One that does not confirm falls through to the drop
            // report, which prints the words that refused it.
            let edge_list = d.primitive == PRIM_TRIANGLE_EDGES
                && !d.vprog.is_empty()
                && d.index_count >= 4
                && edge_list_matches_packed_reading(d);
            if tri_count == 0 && direct.is_none() && !edge_list {
                tally.topology += 1;
                tally.with_shaders += !d.vprog.is_empty() as usize;
                report_drop(DropKind::Topology, di, d, tri_count);
                if stats {
                    println!(
                        "draw {di:>3}: DROPPED - primitive {:#x} is not a triangle topology \
                         ({} indices)",
                        d.primitive, d.index_count
                    );
                }
                continue;
            }
            // Whether this draw's FIXED-FUNCTION representation will be used at all - see
            // `gxp_only`, and the note further down. Decided here because the classifier
            // walks every vertex for it, and that walk is dead when it will not.
            let fixed_function = !self.gxp_only || d.vprog.is_empty();
            // THE LAST UNSPLIT BLOCK OF THE FRAME. See `Phase::BuildClassify`, and note the
            // warning there about reading a per-DRAW row without dividing by its entries.
            let _classify = crate::perf::scope(crate::perf::Phase::BuildClassify);
            let interp = interpret_draw_for(d, !fixed_function);
            // THE GUARD IS DROPPED HERE, and that is the whole point of the phase.
            //
            // A `scope` guard lives to the end of the BLOCK, so leaving it in place timed the
            // entire per-draw body - the texture lookups, the index expansion, everything - under
            // a name that says "classify". It read 0.86 ms of a 1.0 ms `build` and sent a memo
            // after `layout_of`, which turned out to be a rounding error inside it. An instrument
            // whose label does not match its span reads as a finding.
            drop(_classify);
            let _body = crate::perf::scope(crate::perf::Phase::BuildBody);
            // A position-only draw whose colour lives in the guest's shader is NOT dropped
            // when the recompiler can have it: the fixed-function packing has no colour
            // source, but the recompiled pair does. It is carried through marked
            // `shader_only`, and the renderer draws it with the real shaders or reports it
            // missing. Dropping it here is what silently erased a title's solid-colour UI
            // fills. A shader-expanded draw is still dropped: its stream holds sprite
            // RECORDS, so there is no primitive to draw by any path.
            let shader_only = interp.skip && !d.shader_expanded && !d.vprog.is_empty();
            if interp.skip && !shader_only {
                let kind = if d.shader_expanded {
                    tally.expanded += 1;
                    DropKind::Expanded
                } else {
                    tally.colorless += 1;
                    DropKind::Colorless
                };
                tally.with_shaders += !d.vprog.is_empty() as usize;
                report_drop(kind, di, d, tri_count);
                if stats {
                    println!(
                        "draw {di:>3}: DROPPED - {} (tris={tri_count}, stride={}, {} attributes, \
                         {} uniform floats, shaders={})",
                        if d.shader_expanded {
                            "shader-expanded sprite records"
                        } else {
                            "position-only: no texcoord and no vertex colour"
                        },
                        d.vertex_stride,
                        d.attributes.len(),
                        d.uniform_bank_floats(),
                        if d.vprog.is_empty() {
                            "none"
                        } else {
                            "captured"
                        },
                    );
                }
                continue;
            }
            let layout = &interp.layout;

            // The opaque (depth-tested, texel-only, tone-mapped) decision - identical to
            // the software rasterizer's `depth_test`: an MVP-space draw that also writes
            // depth. An MVP draw with depth writes DISABLED is a 2D alpha-blended overlay.
            let opaque = matches!(interp.space, Space::Mvp(_))
                && d.render_state.front_depth_write != SCE_GXM_DEPTH_WRITE_DISABLED;
            // The MVP of any MVP-space draw (for the cull test / behind-eye drop below);
            // depth-range accumulation additionally requires it be opaque.
            let mvp = match &interp.space {
                Space::Mvp(m) => Some(*m),
                _ => None,
            };
            // Cull mode: only 3D (MVP) draws have a meaningful facing; a 2D sprite's
            // winding is submission-defined, so it is never culled (matches `render_scene`).
            let cull_mode = if mvp.is_some() {
                d.render_state.cull_mode
            } else {
                SCE_GXM_CULL_NONE
            };
            // How this draw's back-face state is spelled
            // under two-sided rendering. See `silent_state`.
            let face_plan = super::silent_state::back_face_plan(
                &d.render_state,
                mvp.is_some(),
                d.primitive,
                !d.vprog.is_empty(),
            );
            // The depth range reads either face's write
            // under a split or back-only plan.
            let range_opaque = super::silent_state::depth_range_opaque(
                &d.render_state,
                face_plan,
                mvp.is_some(),
            );

            // ...and if the fixed-function form will not be used, the ONLY thing the per-vertex walk still produces is
            // the opaque depth RANGE, which the recompiled path maps its clip depth
            // through. When that is not wanted either, the whole walk - and the index scan
            // that sizes it - is dead. MEASURED in the browser, where this shows up as
            // `build`: 22.6 ms of a 29.7 ms render, against 6.8 ms for every Vulkan call
            // of the frame put together.
            // Only `ZFix::Range` makes a RECOMPILED draw read the range, and that is known
            // before the scene starts. Everything else is deferred - see the two-pass note
            // at the top of this function. `VITARS_DRAW_STATS` also walks inline, because
            // it reports each draw's OWN span and the second pass does not keep those
            // apart; that only affects a diagnostic run.
            let need_depth_range = range_opaque && mvp.is_some() && (zfix_range || stats);
            let walk = fixed_function || need_depth_range;
            if range_opaque && mvp.is_some() {
                if fixed_function {
                    // This draw's own fixed-function pipeline maps its depth through the
                    // range, so the scene has a reader. (It also walks, just below, so its
                    // own contribution is measured inline.)
                    if !range_has_reader {
                        report_depth_range_reader(di, d);
                    }
                    range_has_reader = true;
                } else if !need_depth_range && let Some(mvp) = mvp {
                    deferred.push((di, *layout, mvp));
                }
            }

            // The largest index referenced, so the vertex buffer covers every index
            // (an out-of-range index decodes to a zero vertex, matching the software
            // path's clamped reads, rather than a GPU out-of-bounds fetch).
            let mut max_idx = 0usize;
            if walk {
                for i in 0..d.index_count as usize {
                    max_idx = max_idx.max(index_at(d, i));
                }
                work.indices_scanned += d.index_count as u64;
            }
            let stride = d.vertex_stride.max(1) as usize;
            let nverts = if walk {
                (d.vertices.len() / stride).max(max_idx + 1)
            } else {
                0
            };
            work.draws += 1;
            work.draws_fixed_function += fixed_function as u64;
            work.verts_walked += nverts as u64;

            // Screen positions of every vertex for MVP draws, so the cull test and
            // behind-eye drop below reuse one projection per vertex (not per triangle).
            // `project` applies the same Y-flip the software rasterizer uses; only the
            // winding SIGN matters here, so any positive surface size gives the identical
            // cull decision as the real target. `None` = behind the eye (w <= 0).
            // Everything below that only feeds the fixed-function representation is skipped
            // when it is dead: on a race frame that is a few hundred thousand vertices'
            // worth of buffer writes, two matrix multiplies per vertex and an index
            // expansion, all of which `encode` then steps over.
            let mut screen_pos: Vec<Option<[f32; 4]>> = if fixed_function && mvp.is_some() {
                Vec::with_capacity(nverts)
            } else {
                Vec::new()
            };

            let (mut draw_dmin, mut draw_dmax) = (f32::INFINITY, f32::NEG_INFINITY);
            let mut vertices = Vec::with_capacity(if fixed_function {
                nverts * GXM_VERTEX_STRIDE as usize
            } else {
                0
            });
            for i in 0..nverts {
                if !fixed_function {
                    // Only the depth range is left, and it reads the position alone. Same
                    // arithmetic as the general arm below, on the same decoded position.
                    let p = decode_vertex_pos(d, layout, i);
                    let m = mvp.expect("need_depth_range implies an MVP");
                    let c = transform(&m, p[0], p[1], p[2]);
                    if c[3] > 1e-4 {
                        let (nx, ny, depth) = (c[0] / c[3], c[1] / c[3], -1.0 / c[3]);
                        if nx.abs() <= 1.0 && ny.abs() <= 1.0 && depth.is_finite() {
                            dmin = dmin.min(depth);
                            dmax = dmax.max(depth);
                            draw_dmin = draw_dmin.min(depth);
                            draw_dmax = draw_dmax.max(depth);
                        }
                    }
                    continue;
                }
                let v = decode_vertex(d, layout, i);
                if fixed_function {
                    vertices.extend_from_slice(&v.pos[0].to_le_bytes());
                    vertices.extend_from_slice(&v.pos[1].to_le_bytes());
                    vertices.extend_from_slice(&v.pos[2].to_le_bytes());
                    // Fold the uv divisor in here (constant per draw, so pre-dividing per
                    // vertex is identical to dividing the interpolated coord).
                    vertices.extend_from_slice(&(v.uv[0] / interp.uv_div[0]).to_le_bytes());
                    vertices.extend_from_slice(&(v.uv[1] / interp.uv_div[1]).to_le_bytes());
                    vertices.extend_from_slice(&v.color);
                    // World-space normal for the opaque lighting term, baked here (object normal
                    // through the draw's model-to-world matrix) so the GPU shader uses it directly
                    // and matches the software rasterizer's `world_normal` exactly. A mesh with no
                    // normal yields `[0,1,0]` (up), the same fallback the software path uses.
                    let wn = world_normal(v.normal, &d.world);
                    vertices.extend_from_slice(&wn[0].to_le_bytes());
                    vertices.extend_from_slice(&wn[1].to_le_bytes());
                    vertices.extend_from_slice(&wn[2].to_le_bytes());
                }
                if fixed_function && mvp.is_some() {
                    // Cull only needs the winding SIGN, so any uniform scale works; ssaa is 1
                    // here (the GPU applies supersampling itself via an enlarged render target).
                    // No viewport for the same reason: a viewport is a positive-area affine map
                    // of both axes, so it cannot change a triangle's winding, and this 4096
                    // grid is not the target the guest's rectangle is stated against.
                    screen_pos.push(project(&v, &interp.space, 4096, 4096, 1.0, None));
                }
                // Accumulate the visible opaque depth range (post-divide c.z/c.w over
                // on-screen vertices) so the GPU can linearly normalize depth into [0,1]
                // at full precision - see `RenderScene::depth_min`/`depth_scale`.
                if range_opaque && let Some(m) = mvp {
                    let c = transform(&m, v.pos[0], v.pos[1], v.pos[2]);
                    if c[3] > 1e-4 {
                        let (nx, ny, depth) = (c[0] / c[3], c[1] / c[3], -1.0 / c[3]);
                        if nx.abs() <= 1.0 && ny.abs() <= 1.0 && depth.is_finite() {
                            dmin = dmin.min(depth);
                            dmax = dmax.max(depth);
                            draw_dmin = draw_dmin.min(depth);
                            draw_dmax = draw_dmax.max(depth);
                        }
                    }
                }
            }

            // Expand the topology into a flat triangle-LIST index buffer with winding
            // NORMALIZED (`tri_indices` un-flips a strip's odd triangles), CPU-culling back
            // faces and dropping behind-eye triangles exactly as the software rasterizer
            // does. Doing the cull here (not via GPU pipeline state) keeps the GPU a
            // pixel-faithful twin with one cull-free pipeline and no per-draw facing state.
            let mut indices =
                Vec::with_capacity(if fixed_function { tri_count * 3 * 4 } else { 0 });
            // A split draw's back-face triangles, for the
            // fixed-function representation: the recompiled
            // passes cull on the GPU, but a fallback draw
            // has no facing state, so its indices are
            // separated here by the same winding test.
            let mut back_indices = (face_plan == super::silent_state::BackFacePlan::Split)
                .then(|| Vec::with_capacity(if fixed_function { tri_count * 3 * 4 } else { 0 }));
            for t in 0..tri_count {
                if !fixed_function {
                    break;
                }
                let vs = tri_indices(d, t);
                if mvp.is_some() {
                    let s: [[f32; 4]; 3] =
                        match [screen_pos[vs[0]], screen_pos[vs[1]], screen_pos[vs[2]]] {
                            [Some(a), Some(b), Some(c)] => [a, b, c],
                            _ => continue, // a vertex is behind the eye - drop the triangle
                        };
                    let area = edge(&s[0], &s[1], &s[2]);
                    if let Some(back) = back_indices.as_mut() {
                        // Guest CW culls back faces, so a
                        // triangle it culls is a back face;
                        // a degenerate triangle covers
                        // nothing and rides the front pass.
                        let target = if cull_backface(area, SCE_GXM_CULL_CW) {
                            back
                        } else {
                            &mut indices
                        };
                        for k in vs {
                            target.extend_from_slice(&(k as u32).to_le_bytes());
                        }
                        continue;
                    }
                    if cull_mode != SCE_GXM_CULL_NONE && cull_backface(area, cull_mode) {
                        continue;
                    }
                }
                for k in vs {
                    indices.extend_from_slice(&(k as u32).to_le_bytes());
                }
            }
            let index_count = (indices.len() / 4) as u32;
            if stats && range_opaque && draw_dmax >= draw_dmin {
                println!(
                    "draw {di:>3}: tris={tri_count:<5} depth [{draw_dmin:.9}, {draw_dmax:.9}] func={:#x} write={:#x} cull={:#x}",
                    d.render_state.front_depth_func,
                    d.render_state.front_depth_write,
                    d.render_state.cull_mode
                );
            }

            let texture = if interp.textured && fixed_function {
                d.albedo().map(|t| self.texture(t, &mut work))
            } else {
                None
            };

            // When the runtime captured the raw shader blobs (recompiler path enabled),
            // attach everything the GXP->WGSL recompiler needs to draw this call with the
            // guest's real shaders. The renderer links + caches a pipeline and falls back to
            // the fixed-function fields above on any link/format error. We carry the RAW guest
            // vertex/index buffers (not the culled canonical ones) so the recompiled pipeline
            // does its own attribute fetch + facing cull.
            let gxp = if !d.vprog.is_empty() {
                // All three lists are DERIVED ONCE per distinct source and shared thereafter -
                // see `gxp_attributes` and `gxp_textures`. The capture already hands every
                // draw with the same bindings one `Arc`; rebuilding a `Vec` from it per draw
                // threw that sharing away one layer down.
                let _binds = crate::perf::scope(crate::perf::Phase::BuildGxpBindings);
                let attributes = self.gxp_attributes(&d.attributes);
                let textures = self.gxp_textures(&d.textures, &mut work);
                // The VERTEX stage's own bindings, uploaded the same way. A vertex program that
                // samples builds its geometry from the fetch, so these decide whether the draw
                // has a mesh at all.
                let vertex_textures = self.gxp_textures(&d.vertex_textures, &mut work);
                // Expand the guest topology into a flat, winding-normalized triangle-LIST u32
                // index buffer (NO CPU cull - the recompiled pipeline culls on the GPU via the
                // guest cull mode, using its own real-shader projection). Indexes into the RAW
                // guest vertex stream `d.vertices`.
                drop(_binds);
                let ikey = IndexKey {
                    buffer: d.indices.as_ptr() as usize,
                    len: d.indices.len(),
                    index_count: d.index_count,
                    primitive: d.primitive,
                    index_format: d.index_format,
                };
                // A 16-BIT GUEST INDEX BUFFER STAYS 16-BIT, AND THAT HALVES THE LARGEST
                // SINGLE UPLOAD A GAMEPLAY FRAME MAKES.
                //
                // This expansion widened every index to u32 "so one index format serves the
                // whole frame" - a tidiness argument, and the index arena is the bigger half of
                // what the renderer uploads: MEASURED on a baseball title's stadium, 1.36 MB of
                // indices a frame against 1.28 MB of vertices, and `writeBuffer` is the single
                // hottest item in a browser profile of the worker at 8.7%. The format is per
                // DRAW at `set_index_buffer`, so a frame carrying both costs nothing.
                //
                // AND EVERY EMITTED INDEX FITS, BY CONSTRUCTION, whichever branch below
                // builds it. The source values come from a 16-bit buffer, so each is already
                // <= 65535; rebasing SUBTRACTS `first_vertex`; and the sparse compaction
                // replaces each with its position in the sorted unique set, which cannot be
                // larger than the number of distinct u16 values. Nothing here can produce a
                // value the source could not hold. The guard below is belt and braces, and it
                // REPORTS rather than truncating - a silently wrapped index draws another
                // triangle, which is the failure this whole module is most careful about.
                //
                // `VITARS_GXP_INDEX16=0` is the OFF arm: u32 everywhere, exactly as before.
                let idx16 = d.index_format == 0 && gxp_index16_enabled();
                let emit = |out: &mut Vec<u8>, v: u32| {
                    if idx16 {
                        if v > u16::MAX as u32 {
                            // Cannot happen - see the argument above - and if it ever does, the
                            // wrap would draw a DIFFERENT triangle and nothing would say so.
                            tracing::warn!(
                                target: "vitars::gxm",
                                index = v,
                                "index expansion: a 16-bit guest index buffer produced an index                                  past 65535, which cannot fit the format it came from - it is                                  TRUNCATED here, so this draw references the wrong vertex. Run                                  with VITARS_GXP_INDEX16=0 and report this: the argument that                                  says it cannot happen is wrong."
                            );
                        }
                        out.extend_from_slice(&(v as u16).to_le_bytes());
                    } else {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                };
                let _iexp = crate::perf::scope(crate::perf::Phase::BuildIndexExpand);
                let gxp_indices = match self.index_cache.get(&ikey) {
                    Some((cached, _)) => {
                        work.index_expand_cached += 1;
                        cached.clone()
                    }
                    None => {
                        if self.index_cache.len() >= INDEX_CACHE_CAP {
                            work.index_cache_clears += 1;
                            self.index_cache.clear();
                        }
                        let mut out = Vec::with_capacity(tri_count * 3 * if idx16 { 2 } else { 4 });
                        match direct {
                            // A line or point list needs no expansion at all - the guest's
                            // own index order IS the primitive order, and the pipeline is
                            // built with the matching topology. Widened to u32 like every
                            // other stream so one index format serves the whole frame, and
                            // TRUNCATED to whole primitives: Vulkan draws what the count says,
                            // and a trailing half-line would read a vertex the guest did not
                            // name.
                            Some(n) => {
                                let whole = (d.index_count as usize / n) * n;
                                for i in 0..whole {
                                    emit(&mut out, index_at(d, i) as u32);
                                }
                            }
                            // An edge list: groups of four words - three vertex indices
                            // and a flags word - expanded into the LINE segments the flags
                            // enable. See `PRIM_TRIANGLE_EDGES` for the measurement that
                            // established this encoding; `edge_list` above already
                            // confirmed it holds for this draw. Truncated to whole groups
                            // for the same reason `Some(n)` truncates to whole primitives.
                            None if edge_list => {
                                for g in 0..d.index_count as usize / 4 {
                                    let [i0, i1, i2] = [
                                        index_at(d, g * 4) as u32,
                                        index_at(d, g * 4 + 1) as u32,
                                        index_at(d, g * 4 + 2) as u32,
                                    ];
                                    let flags = index_at(d, g * 4 + 3) as u32;
                                    for (bit, a, b) in
                                        [(0x100, i0, i1), (0x200, i1, i2), (0x400, i2, i0)]
                                    {
                                        if flags & bit != 0 {
                                            emit(&mut out, a);
                                            emit(&mut out, b);
                                        }
                                    }
                                }
                            }
                            None => {
                                for t in 0..tri_count {
                                    for k in tri_indices(d, t) {
                                        emit(&mut out, k as u32);
                                    }
                                }
                            }
                        }
                        let out: Arc<[u8]> = out.into();
                        work.index_expanded += 1;
                        work.gxp_index_bytes += out.len() as u64;
                        // The SOURCE buffer rides along, and it is not decoration: the key is its
                        // address, and a dropped buffer's address can be reused by an unrelated
                        // mesh. Holding it is what stops that entry from serving someone else's
                        // triangles.
                        self.index_cache
                            .insert(ikey, (out.clone(), d.indices.clone()));
                        out
                    }
                };
                drop(_iexp);
                let gxp_index_count = (gxp_indices.len() / if idx16 { 2 } else { 4 }) as u32;
                work.gxp_vertex_bytes += d.vertices.len() as u64;
                work.gxp_sa_bytes += (d.vert_sa.len() + d.frag_sa.len()) as u64;
                // Diagnostic (`VITARS_GXP_CAPSULE`): the one place a finished `Draw` and its
                // guest programs are both in hand, which is what a capsule needs. Free when the
                // knob is unset - see `maybe_capture`.
                crate::capsule::maybe_capture(d);
                Some(vitars_platform::gpu::GxpRecompile {
                    vprog: d.vprog.clone(),
                    fprog: d.fprog.clone(),
                    fprog_patched_vprog: d.fprog_patched_vprog.clone(),
                    vert_sa: d.vert_sa.clone(),
                    frag_sa: d.frag_sa.clone(),
                    frag_sa_addr: d.frag_sa_addr,
                    mem_windows: d.mem_windows.clone(),
                    frag_mem_windows: d.frag_mem_windows.clone(),
                    frag_store_windows: d.frag_store_windows.clone(),
                    vertices: d.vertices.clone(),
                    vertex_stride: d.vertex_stride,
                    attributes,
                    indices: gxp_indices,
                    index_count: gxp_index_count,
                    index_u32: !idx16,
                    primitive: d.primitive,
                    textures,
                    vertex_textures,
                    depth_write: d.render_state.front_depth_write != SCE_GXM_DEPTH_WRITE_DISABLED,
                    depth_func: d.render_state.front_depth_func,
                    depth_bias: (
                        d.render_state.front_depth_bias_factor,
                        d.render_state.front_depth_bias_units,
                    ),
                    cull_mode: d.render_state.cull_mode,
                    fragment_program_enabled: d.render_state.front_fragment_program_enable
                        != SCE_GXM_FRAGMENT_PROGRAM_DISABLED,
                    fprog_header: d.fragment_program_header,
                    blend: !opaque,
                    blend_state: [
                        d.blend.color_mask,
                        d.blend.color_func,
                        d.blend.alpha_func,
                        d.blend.color_src,
                        d.blend.color_dst,
                        d.blend.alpha_src,
                        d.blend.alpha_dst,
                    ],
                    viewport: d.render_state.viewport,
                    viewport_enable: d.render_state.viewport_enable,
                    stencil: {
                        let s = &d.render_state;
                        [
                            s.front_stencil_func,
                            s.front_stencil_op_fail,
                            s.front_stencil_op_depth_fail,
                            s.front_stencil_op_depth_pass,
                            s.front_stencil_compare_mask,
                            s.front_stencil_write_mask,
                            s.front_stencil_ref,
                            s.back_stencil_func,
                            s.back_stencil_op_fail,
                            s.back_stencil_op_depth_fail,
                            s.back_stencil_op_depth_pass,
                            s.back_stencil_compare_mask,
                            s.back_stencil_write_mask,
                            s.back_stencil_ref,
                        ]
                    },
                    // `SCE_GXM_TWO_SIDED_DISABLED` is 0; any other value is the enabled mode.
                    two_sided: d.render_state.two_sided != 0,
                })
            } else {
                None
            };

            // Everything from the classification to here: the opaque decision, the texture
            // lookups and decodes, the index expansion and the per-draw uniform work. It is
            // the REST of the body, and on this title it is the whole of `build`.
            drop(_body);
            let _record = crate::perf::scope(crate::perf::Phase::BuildRecord);
            // The state this draw carries unapplied,
            // counted where the draw is built whole: a
            // dropped draw renders nothing and counts
            // nothing. See `silent_state`.
            self.silent_state.count_draw(
                &d.render_state,
                face_plan,
                mvp.is_some(),
                d.primitive,
                !d.vprog.is_empty(),
                d.textures
                    .iter()
                    .map(|t| (t.u_addr_mode, t.v_addr_mode, false))
                    .chain(
                        d.vertex_textures
                            .iter()
                            .map(|t| (t.u_addr_mode, t.v_addr_mode, true)),
                    ),
            );
            let mut built_draw = GxmDraw {
                space: to_draw_space(&interp.space),
                vertices,
                indices,
                index_count,
                texture,
                opaque,
                exposure: d.exposure,
                material: vitars_platform::gpu::GxmMaterial {
                    tint: d.material.tint,
                    light_dir: d.material.light_dir,
                    light_col: d.material.light_col,
                    ambient: d.material.ambient,
                },
                gxp,
                shader_only,
                region_clip: vitars_platform::gpu::RegionClip {
                    mode: d.render_state.region_clip_mode,
                    rect: d.render_state.region_clip,
                },
                viewport: d.render_state.viewport,
                viewport_enable: d.render_state.viewport_enable,
                stencil: {
                    let s = &d.render_state;
                    [
                        s.front_stencil_func,
                        s.front_stencil_op_fail,
                        s.front_stencil_op_depth_fail,
                        s.front_stencil_op_depth_pass,
                        s.front_stencil_compare_mask,
                        s.front_stencil_write_mask,
                        s.front_stencil_ref,
                        s.back_stencil_func,
                        s.back_stencil_op_fail,
                        s.back_stencil_op_depth_fail,
                        s.back_stencil_op_depth_pass,
                        s.back_stencil_compare_mask,
                        s.back_stencil_write_mask,
                        s.back_stencil_ref,
                    ]
                },
                two_sided: d.render_state.two_sided != 0,
            };
            // Spell the back-face state the plan decided:
            // one front draw, one back draw, or a pass per
            // face in submission order. Splitting reorders
            // front triangles ahead of back ones within the
            // draw; depth, stencil and blend between the
            // two faces of one draw are the residual that
            // ordering can move.
            match face_plan {
                super::silent_state::BackFacePlan::Front
                | super::silent_state::BackFacePlan::Unapplied => draws.push(built_draw),
                super::silent_state::BackFacePlan::Back => {
                    apply_face_state(&mut built_draw, &d.render_state, true, SCE_GXM_CULL_CCW);
                    draws.push(built_draw);
                }
                super::silent_state::BackFacePlan::Split => {
                    let mut back_draw = built_draw.clone();
                    apply_face_state(&mut built_draw, &d.render_state, false, SCE_GXM_CULL_CW);
                    apply_face_state(&mut back_draw, &d.render_state, true, SCE_GXM_CULL_CCW);
                    back_draw.indices = back_indices.take().unwrap_or_default();
                    back_draw.index_count = (back_draw.indices.len() / 4) as u32;
                    draws.push(built_draw);
                    draws.push(back_draw);
                }
            }
        }
        // PASS TWO: a reader turned up, so the opaque MVP draws the main loop stepped over
        // still have to contribute. On a fully-recompiled scene `range_has_reader` is false
        // and this is skipped entirely, which is the whole point of deferring it.
        if range_has_reader {
            for (di, layout, m) in deferred {
                let d = &scene.draws[di];
                let mut max_idx = 0usize;
                for i in 0..d.index_count as usize {
                    max_idx = max_idx.max(index_at(d, i));
                }
                let stride = d.vertex_stride.max(1) as usize;
                let nverts = (d.vertices.len() / stride).max(max_idx + 1);
                work.indices_scanned += d.index_count as u64;
                work.verts_deferred += nverts as u64;
                for i in 0..nverts {
                    let p = decode_vertex_pos(d, &layout, i);
                    let c = transform(&m, p[0], p[1], p[2]);
                    if c[3] > 1e-4 {
                        let (nx, ny, depth) = (c[0] / c[3], c[1] / c[3], -1.0 / c[3]);
                        if nx.abs() <= 1.0 && ny.abs() <= 1.0 && depth.is_finite() {
                            dmin = dmin.min(depth);
                            dmax = dmax.max(depth);
                        }
                    }
                }
            }
        }
        // Linear depth-normalization params: map the visible opaque depth range to [0,1].
        // A degenerate range (no opaque geometry, or a single coplanar depth) yields
        // scale 0, so every opaque fragment maps to depth 0 (submission order decides, as
        // the software oracle's +INF-clear Less test does among equal depths).
        let (depth_min, depth_scale) = if dmax > dmin {
            (dmin, 1.0 / (dmax - dmin))
        } else {
            (0.0, 0.0)
        };
        BUILD_WORK.lock().unwrap().add(&work);
        tally.report_if_total(&mut self.last_empty);
        if let Some(line) = self.silent_state.finish_scene() {
            tracing::info!(target: "vitars::gxm", "{line}");
        }
        // Carry where this scene draws to, so a renderer can keep the result addressable
        // for a later pass that samples it (see `RttTarget`).
        if let Some(c) = scene.color.as_ref() {
            report_color_surface_format(c);
        }
        let target = scene.color.map(|c| vitars_platform::gpu::RttTarget {
            data_addr: c.data_addr,
            width: c.width,
            height: c.height,
            format: c.format,
            gamma: c.gamma != 0,
            // `SCE_GXM_COLOR_SURFACE_SCALE_MSAA_DOWNSCALE` == 1. Anything else is NONE as far
            // as rasterisation goes - the enum's other values do not ask for a finer raster.
            msaa_downscale: c.scale_mode == 1,
            // How many samples per pixel the RENDER TARGET was created with. The scale mode
            // above says this surface stores a resolved image; this says what was resolved
            // into it. See `gpu::gxm_sample_count`.
            multisample: scene.multisample,
            stride_px: c.stride_pixels,
        });
        // Where this scene's DEPTH lands, for the same reason as `target` above: a later pass
        // that samples this depth names exactly this address.
        let depth_addr = scene.depth.map(|d| d.depth_addr).unwrap_or(0);
        // A depth-only pass has no colour surface to take an extent from, and a
        // `SceGxmDepthStencilSurface` carries none. Take the draws' viewport, which is the
        // guest's own statement of the pixel region it rasterises into (GXM's viewport is
        // offset/scale in pixels, so the width is `2*|xScale|`) - and only when the viewport
        // is actually in effect, because with it disabled the transform is the render
        // target's and says nothing. See `RenderScene::depth_extent`.
        //
        // IT IS TAKEN FROM EVERY DRAW, NOT THE FIRST, AND THE AGREEMENT IS THE POINT.
        // Reading only `draws.first()` makes the extent a GUESS that happens to be right
        // whenever the pass is uniform - which is every pass anyone has looked at, so the
        // reporting had to hedge forever and say "this size is DERIVED" on every run. A derived
        // value that every contributing draw agrees on is not a guess, it is a measurement: if
        // all the viewport-enabled draws in the pass name one rectangle, that rectangle IS the
        // guest's statement of the region, and there is nothing left to warn about. If they
        // disagree there is a real ambiguity, and THAT is worth saying out loud - so the caller
        // is told which of the two it got instead of being told the size is derived either way.
        // THE RENDER TARGET'S OWN EXTENT DECIDES WHERE IT IS KNOWN.
        //
        // The viewport agreement below is an inference, and it is off by exactly the border a
        // title insets: one title's 2048x1024 shadow map has every draw agreeing on a viewport
        // of 2046x1022 - a one-texel border, which is what a shadow map does to stop its clamp
        // bleeding - so the depth-only target came out two texels short in each axis and every
        // later pass sampling it read the map through coordinates scaled by 2048/2046. The
        // render target's extent is the guest's own number, so where it is known there is
        // nothing to infer. See `Scene::target_extent`.
        let depth_extent = if target.is_none()
            && depth_addr != 0
            && let Some((w, h)) = scene.target_extent
        {
            Some((w, h, true))
        } else if target.is_none() && depth_addr != 0 {
            let mut seen: Option<(u32, u32)> = None;
            let mut agreed = true;
            for d in scene
                .draws
                .iter()
                .filter(|d| d.render_state.viewport_enable == 0)
            {
                let v = d.render_state.viewport;
                let e = ((2.0 * v[1].abs()) as u32, (2.0 * v[3].abs()) as u32);
                if e.0 <= 1 || e.1 <= 1 {
                    continue;
                }
                match seen {
                    None => seen = Some(e),
                    // Keep the LARGEST, so an ambiguous pass still gets a target big enough for
                    // every draw in it rather than one that clips the others.
                    Some(prev) if prev != e => {
                        agreed = false;
                        seen = Some((prev.0.max(e.0), prev.1.max(e.1)));
                    }
                    Some(_) => {}
                }
            }
            seen.map(|(w, h)| (w, h, agreed))
        } else {
            None
        };
        let depth_extent_ambiguous = matches!(depth_extent, Some((_, _, false)));
        let depth_extent = depth_extent.map(|(w, h, _)| (w, h));
        RenderScene {
            // Carried through untouched: the builder turns DRAWS into render state, and a pair
            // the patcher named has no draw yet - that is the whole point of it arriving early.
            precompile: scene.precompile.clone(),
            draws,
            target,
            depth_min,
            depth_scale,
            depth_addr,
            depth_load_addr: scene
                .depth
                .map(|d| d.load_addr)
                .filter(|&a| a != 0)
                .unwrap_or(depth_addr),
            stencil_addr: scene
                .depth
                .map(|d| d.stencil_addr)
                .filter(|&s| s != depth_addr)
                .unwrap_or(0),
            stencil_clear: scene
                .depth
                .map(|d| (d.background_control & 0xff) as u8)
                .unwrap_or(0),
            depth_clear: scene_depth_clear(scene.depth.as_ref()),
            depth_extent,
            depth_extent_ambiguous,
            zls_control: scene.depth.map_or(0, |d| d.zls_control),
        }
    }
}






/// The depth a scene's pass starts from: its surface's `backgroundDepth` (see
/// `RenderScene::depth_clear`), 1.0 with no surface, and 1.0 under
/// `VITARS_GXM_BACKGROUND_DEPTH=0`. A value outside [0, 1] (or not a number) is not a depth
/// the attachment can hold, so it is clamped rather than handed to the clear.
pub(super) fn scene_depth_clear(depth: Option<&crate::capture::DepthSurface>) -> f32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        vitars_platform::knobs::var("VITARS_GXM_BACKGROUND_DEPTH")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    });
    match depth {
        Some(d) if on => {
            let v = f32::from_bits(d.background_depth);
            if v.is_nan() { 1.0 } else { v.clamp(0.0, 1.0) }
        }
        _ => 1.0,
    }
}

/// The software rasteriser's starting depth for a scene: the surface's `backgroundDepth` (see
/// [`scene_depth_clear`]), except that the DEFAULT 1.0 stays `INFINITY`, the value this
/// rasteriser has always started from - identical for every fragment at or inside the far
/// plane, and it keeps a fragment the projection put past it passing a LESS test as before.
/// MEASURED need: a fighting title clears to 0.0 and tests `GREATER_EQUAL` (a reversed range);
/// from `INFINITY` nothing could pass, and the oracle agreed with the GPU path's wrong picture.
pub(super) fn soft_depth_clear(scene: &Scene) -> f32 {
    let v = scene_depth_clear(scene.depth.as_ref());
    if v >= 1.0 { f32::INFINITY } else { v }
}

/// `VITARS_DRAW_STATS` (diagnostic), cached: asked per scene and per draw batch.
pub(super) fn draw_stats() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VITARS_DRAW_STATS").is_ok())
}
