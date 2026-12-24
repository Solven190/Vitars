use crate::host_calls::{GuestCtx, VitaState};


/// Complete the frame's scenes ended so far, up to `through` (one past the last scene
/// index), at a point where the GUEST WAITS FOR THE GPU: render them in submission order
/// and put the pixels of every CPU-readable (small) target back into guest memory before
/// the wait returns. See `VitaState::complete_scene_now` for the failure this closes.
///
/// THIS RUNS AT THE TITLE'S OWN SYNC POINTS - `sceGxmFinish` and a
/// `sceGxmNotificationWait` on a scene's notification - AND NOWHERE ELSE. Those are the
/// only places the hardware promises a CPU read of a render target sees the scene, so they
/// are the only places a completion is owed; a title reading a target without one races
/// its own GPU on the device and reads the previous contents, which is exactly what the
/// frame-end write-back leaves here. `sceGxmEndScene` used to complete a small target on
/// the FIRST SIGHT of its address instead. A title that allocates fresh small targets every
/// frame (text and sprite caches) turned that into two GPU round trips per frame, each
/// waiting behind the whole queue: MEASURED on a phone at 1.1-4.4 ms per `sceGxmEndScene`,
/// 353 ms and 2,120 ms of a window, the largest host cost of its gameplay.
///
/// Nothing happens when the batch holds no small target: a big target is not written back
/// (see `rtt_writeback`), so completing it early is a round trip nobody can observe.
///
/// Returns `true` when the calling thread must BLOCK (asynchronous frontend - the batch is
/// in `pending_early` and the run loop finishes it).
pub(in crate::vita) fn complete_scenes_through(ctx: &mut GuestCtx, st: &mut VitaState, through: usize) -> bool {
    // The guest is waiting for the GPU, so every outstanding scene's bytes are final now. Read
    // on the resolver worker when one is up (the thread blocks until it is applied - see
    // `VitaState::queue_sync_resolve`), else here.
    let queued = st.queue_sync_resolve();
    if !queued {
        st.resolve_deferred_geometry(ctx);
    }
    // A queued resolve owes the thread a wait even when no scene needs completing: an EMPTY
    // batch parks it until the run worker has applied the bytes, and wakes it with nothing to
    // render.
    let park_for_resolve = |st: &mut VitaState| {
        let n = st.capture.scenes.len();
        st.pending_early = Some((st.current_thread(), n, n));
        true
    };
    let cap = crate::rtt_writeback::rtt_writeback_texels();
    if cap == 0 {
        return queued && park_for_resolve(st);
    }
    let small = |scene: &crate::capture::Scene| {
        scene
            .color
            .is_some_and(|c| c.width.max(1) * c.height.max(1) <= cap)
    };
    // IN SUBMISSION ORDER, WITH EVERYTHING THIS FRAME OWES IT. The hardware completes
    // scenes in the order they were ended, so a probe that samples a cube whose faces ended
    // earlier in the same frame samples the RENDERED faces. Completing the probe alone
    // painted it from a cube nobody had drawn yet - the poison colour, the same wrong ambient
    // by a different route. Every not-yet-completed scene of the frame comes with it.
    let n = through.min(st.capture.scenes.len());
    let start = st.capture.scenes[..n]
        .iter()
        .rposition(|s| s.completed_early)
        .map_or(0, |i| i + 1)
        .max(
            st.capture
                .scenes
                .len()
                .saturating_sub(st.capture.frame_scene_count_so_far()),
        );
    if start >= n {
        return queued && park_for_resolve(st);
    }
    // Only the DISPLAY buffer's own passes stay out (they compose the frame at its end;
    // rendered here they would be lost) - see below.
    let display: Vec<u32> = st.capture.presents.iter().rev().take(4).copied().collect();
    let in_batch =
        |s: &crate::capture::Scene| s.color.is_none_or(|c| !display.contains(&c.data_addr));
    if !st.capture.scenes[start..n]
        .iter()
        .any(|s| in_batch(s) && small(s))
    {
        return queued && park_for_resolve(st);
    }
    if st.complete_scene_now.is_none() && !st.complete_scene_async {
        if crate::rtt_writeback::report_once(0x6e00_0000_0000_0000) {
            tracing::warn!(target: "vitars::gxm", "gxm rtt: the guest waited for the GPU with a small target's scene outstanding and NO completion hook installed - a CPU read of it this frame sees the allocator's fill");
        }
        return false;
    }
    if st.complete_scene_now.is_none() {
        // Asynchronous frontend: park the thread on the batch; the run loop finishes it.
        st.pending_early = Some((st.current_thread(), start, n));
        return true;
    }
    if st
        .complete_scene_available
        .as_ref()
        .is_some_and(|available| !available())
    {
        // The hook stands but its renderer does not (direct Vulkan on Android):
        // cloning the batch for it is pure waste, and marking the scenes
        // completed early would be a lie the frame render then skips on.
        return queued && park_for_resolve(st);
    }
    // EVERY preceding scene of the frame comes along, not only the small ones: a small
    // target that SAMPLES a big pass rendered earlier in the same frame has to see THIS
    // frame's pass, as the hardware would have completed it first. MEASURED: completing
    // the small scenes alone changed two frames of a racer and of a hover title - their
    // blur targets sampled the previous frame's world. Only the DISPLAY buffer's own passes
    // stay out (they compose the frame at its end; rendered here they would be lost).
    let batch: Vec<crate::capture::Scene> = st.capture.scenes[start..n]
        .iter()
        .filter(|s| in_batch(s))
        .cloned()
        .collect();
    let Some(readbacks) = ({
        let hook = st.complete_scene_now.as_mut().expect("checked above");
        hook(&batch)
    }) else {
        // The renderer went away between the availability check and the call:
        // nothing rendered, so nothing is marked completed early.
        return queued && park_for_resolve(st);
    };
    let mut written = 0usize;
    for scene in &batch {
        let Some(c) = scene.color else { continue };
        for (addr, w, h, rgba) in &readbacks {
            if *addr != c.data_addr {
                continue;
            }
            // THE WHOLE TARGET, NOT ITS FIRST 4 KB. `apply_one` reads its region at `addr`
            // (the latch's 4096-byte prefix, then under SMP the whole span it hashes against
            // the submission), and the write closure holds `ctx`, so the bytes are taken here
            // once, `probe_len` of them as the frame-end path does. MEASURED on a baseball
            // title: a 4 KB snapshot let only targets of at most 4 KB through (its 32x32
            // exposure probe); every 128x128 ambient probe was refused at the guest's GPU wait,
            // the stadium's first frame read its allocator's poison as a 50x ambient, and the
            // ground map baked from it washed out the whole at-bat.
            let probe = ctx.read_bytes(*addr, crate::rtt_writeback::probe_len(*w, *h, &c));
            let ok = crate::rtt_writeback::apply_one(
                *addr,
                *w,
                *h,
                rgba,
                &c,
                // A prefix per request - never shrinking the snapshot, which the latch's 4096-byte
                // read used to do before the whole-region read came.
                &mut |_, n| probe[..n.min(probe.len())].to_vec(),
                &mut |a, b| ctx.write_bytes(a, b),
            );
            if ok {
                written += 1;
                if crate::rtt_writeback::report_once(0x7000_0000_0000_0000 ^ *addr as u64) {
                    let (w, h) = (*w as usize, *h as usize);
                    let t = if w > 24 && h > 1 {
                        rgba[(w + 24) * 4..(w + 24) * 4 + 4].to_vec()
                    } else {
                        Vec::new()
                    };
                    tracing::info!(target: "vitars::status", "gxm rtt: first completion of {addr:#010x} ({w}x{h}) in a batch of {}: texel(24,1)={t:?}", batch.len());
                }
            }
        }
    }
    for s in st.capture.scenes[start..n].iter_mut() {
        if in_batch(s) {
            s.completed_early = true;
        }
    }
    if written > 0 {
        for s in st.capture.scenes[start..n].iter().rev() {
            if let Some(c) = s.color.filter(|_| in_batch(s) && small(s)) {
                report_completed_early(c.data_addr, c.width, c.height);
                break;
            }
        }
    }
    false
}

/// Once per target SHAPE: a small target was rendered and written back at the guest's own
/// GPU wait. Keyed on the shape rather than the address because a title that allocates a
/// fresh small target every frame would otherwise print one line per frame.
pub fn report_completed_early(addr: u32, w: u32, h: u32) {
    if crate::rtt_writeback::report_once(0x6d00_0000_0000_0000 ^ ((w as u64) << 32 | h as u64)) {
        tracing::info!(
            target: "vitars::status",
            "gxm rtt: target {addr:#010x} ({w}x{h}) is rendered and written back AT THE \
             GUEST'S OWN GPU WAIT (sceGxmFinish / sceGxmNotificationWait) - a CPU read of it \
             after the wait sees the picture, not the allocator's fill"
        );
    }
}

/// int sceGxmFinish(context)
///
/// Block until every scene ended on the context has been rendered. The frame's scenes are
/// completed here - and the CPU-readable ones written back to guest memory - so a read of a
/// render target after this call sees its pixels. See [`complete_scenes_through`].
/// `int sceGxmDisplayQueueFinish(void)`: block until every display-queue entry submitted so
/// far has had its callback run - see [`VitaState::display_queue_finish`].
pub(in crate::vita) fn display_queue_finish(ctx: &mut GuestCtx, st: &mut VitaState) -> crate::SvcOutcome {
    st.geometry_sync_point(ctx);
    ctx.ret(0);
    if st.display_queue_finish() {
        crate::SvcOutcome::Block
    } else {
        crate::SvcOutcome::Continue
    }
}

pub(in crate::vita) fn finish(ctx: &mut GuestCtx, st: &mut VitaState) -> crate::SvcOutcome {
    let n = st.capture.scenes.len();
    let blocked = complete_scenes_through(ctx, st, n);
    ctx.ret(0);
    if blocked {
        crate::SvcOutcome::Block
    } else {
        crate::SvcOutcome::Continue
    }
}

// the TRANSFER ENGINE
//
// A second, fixed-function path beside the 3D pipeline: it moves a rectangle of pixels
// between two guest allocations with no scene, no shader and no render target. A title
// reaches for it exactly where a draw would be overkill - a thumbnail of the frame it just
// presented, a half-resolution copy to seed a blur, a decoded video plane into a texture.
// Both calls here are SYNCHRONOUS in this engine: the pixels are moved on the CPU before
// the call returns, so the notification is signalled immediately and the sync object has
// nothing left to wait for.

/// Bytes per pixel of a `SceGxmTransferFormat`, or `None` for one this engine cannot size.
pub(in crate::vita) fn transfer_bpp(format: u32) -> Option<usize> {
    match format & 0x003f_0000 {
        0x0000_0000 => Some(1), // U8_R
        // U4U4U4U4 / U1U5U5U5 / U5U6U5 / U8U8_GR
        0x0001_0000 | 0x0002_0000 | 0x0003_0000 | 0x0004_0000 => Some(2),
        0x0005_0000 => Some(3), // U8U8U8_BGR
        0x0006_0000 => Some(4), // U8U8U8U8_ABGR
        // the four 4:2:2 YUV packings, two bytes a pixel
        0x0007_0000 | 0x0008_0000 | 0x0009_0000 | 0x000a_0000 => Some(2),
        0x000d_0000 => Some(4),  // U2U10U10U10_ABGR
        0x000f_0000 => Some(2),  // RAW16
        0x0011_0000 => Some(4),  // RAW32
        0x0012_0000 => Some(8),  // RAW64
        0x0013_0000 => Some(16), // RAW128
        _ => None,
    }
}

/// The BIT FIELDS of a packed transfer format, as `(shift, bits)` per channel, or `None` for
/// one whose channels are not packed bit fields.
///
/// # Why the channel ORDER does not matter here
/// The only thing done with these is averaging four texels channel by channel, and averaging is
/// per FIELD: it needs each field's position and width, not which colour it carries. So a
/// downscale can be exact for `U4U4U4U4` without this engine having to commit to whether the
/// low nibble is alpha or blue - a commitment that would need a render oracle to settle and
/// that nothing here depends on.
pub(in crate::vita) fn transfer_fields(kind: u32) -> Option<&'static [(u32, u32)]> {
    Some(match kind {
        0x0001_0000 => &[(0, 4), (4, 4), (8, 4), (12, 4)], // U4U4U4U4
        0x0002_0000 => &[(0, 5), (5, 5), (10, 5), (15, 1)], // U1U5U5U5
        0x0003_0000 => &[(0, 5), (5, 6), (11, 5)],         // U5U6U5
        0x000d_0000 => &[(0, 10), (10, 10), (20, 10), (30, 2)], // U2U10U10U10_ABGR
        _ => return None,
    })
}

/// The 2x2 mean of four PACKED texels, field by field, rounded the way the byte path rounds.
///
/// Pure and separate from [`transfer_downscale`] so the claim that it agrees with the
/// byte-per-channel path is a TEST rather than a comment - see
/// `packed_averaging_agrees_with_the_byte_path_on_eight_bit_fields`.
/// [`average_packed`] for `U4U4U4U4` - four 4-bit fields - done four fields at once in byte
/// lanes. Each lane sums four nibbles (at most 60), so no lane carries into the next, and
/// `(sum + 2) >> 2` masked to four bits is exactly the per-field `(sum + 2) / 4`.
pub(in crate::vita) fn average_u4x4(t: [u32; 4]) -> u32 {
    let spread = |v: u32| (v & 0x0f0f) | ((v & 0xf0f0) << 12);
    let sum = spread(t[0]) + spread(t[1]) + spread(t[2]) + spread(t[3]);
    let r = ((sum + 0x0202_0202) >> 2) & 0x0f0f_0f0f;
    (r & 0x0f0f) | ((r >> 12) & 0xf0f0)
}

pub(in crate::vita) fn average_packed(fields: &[(u32, u32)], t: [u32; 4]) -> u32 {
    let mut out = 0u32;
    for &(shift, bits) in fields {
        let mask = if bits >= 32 {
            u32::MAX
        } else {
            (1u32 << bits) - 1
        };
        let sum: u32 = t.iter().map(|v| (v >> shift) & mask).sum();
        out |= (((sum + 2) / 4) & mask) << shift;
    }
    out
}

/// The layout bits of a `SceGxmTransferType`. Only `SCE_GXM_TRANSFER_LINEAR` (zero) is
/// moved here: the tiled and swizzled layouts hold the same pixels in a different order,
/// and copying them as if they were linear would scramble the rectangle.
pub(in crate::vita) const TRANSFER_TYPE_MASK: u32 = 0x00c0_0000;

/// The `SceGxmTransferType` layout, by name, for a report that would otherwise say only that
/// the layout was refused.
pub(in crate::vita) fn transfer_layout_name(ty: u32) -> &'static str {
    match ty & TRANSFER_TYPE_MASK {
        0x0000_0000 => "LINEAR",
        0x0040_0000 => "TILED",
        0x0080_0000 => "SWIZZLED",
        _ => "UNKNOWN",
    }
}

/// The format field of a `SceGxmTransferFormat`, without the layout bits a caller may or
/// may not have folded into the same word.
pub(in crate::vita) fn transfer_kind(format: u32) -> u32 {
    format & 0x003f_0000
}

/// Signal a `SceGxmNotification` if the call was given one: `*address = value`.
///
/// Immediately, because the transfer has already happened by the time the guest gets
/// control back. A notification the guest then waits on with `sceGxmNotificationWait` must
/// already be satisfied, or the wait is a park with nothing behind it to release it.
pub(in crate::vita) fn transfer_notify(ctx: &mut GuestCtx, notification: u32) {
    if notification == 0 {
        return;
    }
    let addr = ctx.read_u32(notification);
    let value = ctx.read_u32(notification + 4);
    if addr != 0 {
        ctx.write_u32(addr, value);
    }
}

/// Whether a colour-keyed copy admits one texel: `PASS` (1) copies the texels
/// matching the key, `REJECT` (2) copies the rest, and a match is
/// `(texel & mask) == (value & mask)` over the texel as stored. The key and mask
/// are one word each, so a texel wider than four bytes has no key reading and the
/// caller refuses it rather than comparing a prefix.
pub(in crate::vita) fn colour_key_admits(mode: u32, value: u32, mask: u32, texel: &[u8]) -> bool {
    let mut word = 0u32;
    for (i, b) in texel.iter().enumerate() {
        word |= (*b as u32) << (8 * i);
    }
    let matches = word & mask == value & mask;
    matches == (mode == 1)
}

/// int sceGxmTransferCopy(width, height, colorKeyValue, colorKeyMask, colorKeyMode,
///     srcFormat, srcType, srcAddress, srcX, srcY, srcStride,
///     destFormat, destType, destAddress, destX, destY, destStride,
///     syncObject, syncFlags, notification)  -- 20 args, 16 of them on the stack.
pub(in crate::vita) fn transfer_copy(ctx: &mut GuestCtx) {
    let (width, height) = (ctx.arg(0), ctx.arg(1));
    let (color_key_value, color_key_mask, color_key_mode) = (ctx.arg(2), ctx.arg(3), ctx.arg(4));
    let (src_format, src_type, src_addr) = (ctx.arg(5), ctx.arg(6), ctx.arg(7));
    let (src_x, src_y, src_stride) = (ctx.arg(8), ctx.arg(9), ctx.arg(10) as i32);
    let (dst_format, dst_type, dst_addr) = (ctx.arg(11), ctx.arg(12), ctx.arg(13));
    let (dst_x, dst_y, dst_stride) = (ctx.arg(14), ctx.arg(15), ctx.arg(16) as i32);
    let notification = ctx.arg(19);
    let (Some(sbpp), Some(dbpp)) = (transfer_bpp(src_format), transfer_bpp(dst_format)) else {
        report_transfer_unsupported(
            "sceGxmTransferCopy",
            "a format it cannot size",
            src_format,
            dst_format,
        );
        ctx.ret(0);
        return;
    };
    let linear = src_type & TRANSFER_TYPE_MASK == 0 && dst_type & TRANSFER_TYPE_MASK == 0;
    let same = sbpp == dbpp && transfer_kind(src_format) == transfer_kind(dst_format);
    // A colour key this engine cannot apply exactly - an unknown mode, or a texel
    // wider than the 32-bit key - refuses the copy whole, like the other refusals
    // here: an unkeyed copy would overwrite texels the guest asked to preserve.
    if color_key_mode > 2 || (color_key_mode != 0 && sbpp > 4) {
        report_transfer_unsupported(
            "sceGxmTransferCopy",
            "a COLOR KEY it cannot apply",
            src_format,
            dst_format,
        );
        ctx.ret(0);
        return;
    }
    // A LINEAR SOURCE INTO A SWIZZLED DESTINATION, where the destination's extent is
    // DETERMINED rather than assumed.
    //
    // A swizzled destination is addressed by `morton_index(x, y, pw, ph)`, which needs the
    // destination IMAGE's padded extent - and this call passes only a rectangle and a stride.
    // Reading the extent off `destStride` would be a guess, and a wrong one places every texel
    // somewhere plausible and wrong: a SCRAMBLED rectangle instead of a stale one, which is
    // worse and much harder to see. So this arm takes only the shape where the RECTANGLE
    // itself settles the extent - it starts at the origin and is a square power of two, so the
    // image can be nothing but `width x width` - and everything else keeps the refusal.
    //
    // MEASURED on a football title, which is why the guard is this shape and not a guess: its
    // four refused copies are `128x128, 64x64, 32x32, 16x16`, every one at `dst 0,0`, square,
    // power of two, with `dst_stride / bpp` equal to the width exactly. That is a MIP CHAIN
    // being uploaded into a swizzled texture, and under the old refusal none of it was written.
    let swizzled_upload = !linear
        && same
        && src_type & TRANSFER_TYPE_MASK == 0
        && dst_type & TRANSFER_TYPE_MASK == 0x0080_0000
        && dst_x == 0
        && dst_y == 0
        && width == height
        && width.is_power_of_two();
    if swizzled_upload {
        // `morton_tables` splits the index into a per-column and a per-row term, asserted to be
        // the same function as `morton_index` - one add per texel instead of its per-bit loop.
        let (xs, ys) = crate::software_rasterizer::morton_tables(width, height, width, height);
        let s = src_addr
            .wrapping_add(src_y.wrapping_mul(src_stride as u32))
            .wrapping_add(src_x * sbpp as u32);
        for y in 0..height {
            let from = s.wrapping_add(src_stride.wrapping_mul(y as i32) as u32);
            let row = ctx.read_bytes(from, width as usize * sbpp);
            for x in 0..width {
                let at = (xs[x as usize] + ys[y as usize]) as usize * dbpp;
                let o = x as usize * sbpp;
                if color_key_mode == 0
                    || colour_key_admits(
                        color_key_mode,
                        color_key_value,
                        color_key_mask,
                        &row[o..o + sbpp],
                    )
                {
                    ctx.write_bytes(dst_addr.wrapping_add(at as u32), &row[o..o + sbpp]);
                }
            }
        }
        transfer_notify(ctx, notification);
        ctx.ret(0);
        return;
    }
    if !linear || !same {
        let reason = if linear {
            "a format CONVERSION"
        } else {
            "a TILED or SWIZZLED layout"
        };
        report_transfer_unsupported_typed(
            "sceGxmTransferCopy",
            reason,
            src_format,
            dst_format,
            Some(src_type),
            Some(dst_type),
        );
        // AND THE GEOMETRY, because that is what a FIX for this needs and what the report
        // cannot be written without asking for twice.
        //
        // A swizzled destination is addressed by `morton_index(x, y, pw, ph)`, which needs the
        // destination IMAGE's power-of-two-padded extent - and this call passes only a
        // rectangle and a stride. Whether `destStride` carries the image width (so `pw, ph`
        // follow from it) or is ignored for a swizzled surface is NOT established here, and a
        // wrong reading would place every texel somewhere plausible and wrong: a SCRAMBLED
        // rectangle instead of a stale one, which is strictly worse and much harder to see.
        // So the numbers are printed and the copy is still refused, rather than guessed
        // [[vitars-a-claim-must-fit-the-width-it-names]].
        report_transfer_geometry(
            width, height, src_x, src_y, src_stride, dst_x, dst_y, dst_stride, sbpp, dbpp,
        );
        ctx.ret(0);
        return;
    }
    if width != 0 && height != 0 {
        let s = src_addr
            .wrapping_add(src_y.wrapping_mul(src_stride as u32))
            .wrapping_add(src_x * sbpp as u32);
        let d = dst_addr
            .wrapping_add(dst_y.wrapping_mul(dst_stride as u32))
            .wrapping_add(dst_x * dbpp as u32);
        let row_bytes = width as usize * sbpp;
        for y in 0..height {
            let from = s.wrapping_add(src_stride.wrapping_mul(y as i32) as u32);
            let to = d.wrapping_add(dst_stride.wrapping_mul(y as i32) as u32);
            let row = ctx.read_bytes(from, row_bytes);
            if color_key_mode == 0 {
                ctx.write_bytes(to, &row);
            } else {
                // Keyed: only the admitted texels land; the rest of the
                // destination row keeps its old contents.
                for x in 0..width as usize {
                    let texel = &row[x * sbpp..(x + 1) * sbpp];
                    if colour_key_admits(color_key_mode, color_key_value, color_key_mask, texel) {
                        ctx.write_bytes(to.wrapping_add((x * dbpp) as u32), texel);
                    }
                }
            }
        }
    }
    transfer_notify(ctx, notification);
    ctx.ret(0);
}

/// int sceGxmTransferFill(uint32_t color, SceGxmTransferFormat destFormat, void *destAddress,
///     destX, destY, destWidth, destHeight, int32_t destStride, syncObject, syncFlags,
///     notification)  -- 11 args, 7 of them on the stack.
///
/// Fills a rectangle of a LINEAR surface with one texel value. The call takes no layout type
/// (unlike [`transfer_copy`]), so the destination is addressed row by row through its stride,
/// as `sceGxmTransferCopy` addresses a linear one. `color` is the texel AS STORED in
/// `destFormat`: its low `bpp` bytes, little-endian, are written to every texel, which is the
/// only reading under which one 32-bit word can fill every format - a 16-bit format takes the
/// low halfword, the 24-bit BGR format the low three bytes. A format wider than the word
/// (RAW64/RAW128) has no such reading and is refused by name, as an unsized one is, rather
/// than filled with a guessed replication. The notification is signalled at once, for the
/// reason [`transfer_notify`] gives.
pub(in crate::vita) fn transfer_fill(ctx: &mut GuestCtx) {
    let (color, dst_format, dst_addr) = (ctx.arg(0), ctx.arg(1), ctx.arg(2));
    let (dst_x, dst_y) = (ctx.arg(3), ctx.arg(4));
    let (width, height, dst_stride) = (ctx.arg(5), ctx.arg(6), ctx.arg(7) as i32);
    let notification = ctx.arg(10);
    match transfer_bpp(dst_format) {
        Some(bpp) if bpp <= 4 => {
            if width != 0 && height != 0 {
                let texel = &color.to_le_bytes()[..bpp];
                let row: Vec<u8> = texel
                    .iter()
                    .copied()
                    .cycle()
                    .take(width as usize * bpp)
                    .collect();
                let d = dst_addr
                    .wrapping_add(dst_y.wrapping_mul(dst_stride as u32))
                    .wrapping_add(dst_x * bpp as u32);
                for y in 0..height {
                    let to = d.wrapping_add(dst_stride.wrapping_mul(y as i32) as u32);
                    ctx.write_bytes(to, &row);
                }
            }
            transfer_notify(ctx, notification);
        }
        Some(_) => report_transfer_unsupported(
            "sceGxmTransferFill",
            "a format wider than the 32-bit fill value",
            dst_format,
            dst_format,
        ),
        None => report_transfer_unsupported(
            "sceGxmTransferFill",
            "a format it cannot size",
            dst_format,
            dst_format,
        ),
    }
    ctx.ret(0);
}

/// int sceGxmTransferDownscale(srcFormat, srcAddress, srcX, srcY, srcWidth, srcHeight,
///     srcStride, destFormat, destAddress, destX, destY, destStride,
///     syncObject, syncFlags, notification)  -- 15 args, 11 of them on the stack.
///
/// The hardware halves the rectangle by averaging each 2x2 source block, which is what a
/// title wants for a thumbnail or the first step of a blur chain. Only the formats whose
/// channels are single bytes can be averaged component-wise here; a packed 16-bit or YUV
/// one would need its own unpack and is refused rather than smeared.
pub(in crate::vita) fn transfer_downscale(ctx: &mut GuestCtx) {
    let (src_format, src_addr) = (ctx.arg(0), ctx.arg(1));
    let (src_x, src_y) = (ctx.arg(2), ctx.arg(3));
    let (src_w, src_h, src_stride) = (ctx.arg(4), ctx.arg(5), ctx.arg(6) as i32);
    let (dst_format, dst_addr) = (ctx.arg(7), ctx.arg(8));
    let (dst_x, dst_y, dst_stride) = (ctx.arg(9), ctx.arg(10), ctx.arg(11) as i32);
    let notification = ctx.arg(14);
    let (Some(sbpp), Some(dbpp)) = (transfer_bpp(src_format), transfer_bpp(dst_format)) else {
        report_transfer_unsupported(
            "sceGxmTransferDownscale",
            "a format it cannot size",
            src_format,
            dst_format,
        );
        ctx.ret(0);
        return;
    };
    // U8_R, U8U8_GR, U8U8U8_BGR and U8U8U8U8_ABGR are exactly the byte-per-channel family.
    let byte_channels = matches!(
        transfer_kind(src_format),
        0x0000_0000 | 0x0004_0000 | 0x0005_0000 | 0x0006_0000
    );
    let same_kind = sbpp == dbpp && transfer_kind(src_format) == transfer_kind(dst_format);
    // A PACKED format is averaged PER BIT FIELD rather than refused.
    //
    // This used to take the byte-per-channel family and refuse everything else, so a title
    // downscaling a `U4U4U4U4` or `U5U6U5` surface got its destination left UNTOUCHED and a
    // success code - a stale rectangle with nothing to say so. Averaging a packed texel needs
    // only each field's position and width (see `transfer_fields`), which the format gives
    // exactly, so the result is the same 2x2 mean the byte path produces and not an
    // approximation. MEASURED on a football title: its `sceGxmTransferDownscale` is
    // `0x00010000` (U4U4U4U4) on both sides, which this refused outright.
    let packed = (!byte_channels && same_kind)
        .then(|| transfer_fields(transfer_kind(src_format)))
        .flatten();
    if (!byte_channels && packed.is_none()) || !same_kind {
        report_transfer_unsupported(
            "sceGxmTransferDownscale",
            "a format whose channels are neither single bytes nor packed bit fields",
            src_format,
            dst_format,
        );
        ctx.ret(0);
        return;
    }
    let (out_w, out_h) = (src_w / 2, src_h / 2);
    if out_w != 0 && out_h != 0 {
        let s0 = src_addr
            .wrapping_add(src_y.wrapping_mul(src_stride as u32))
            .wrapping_add(src_x * sbpp as u32);
        let d0 = dst_addr
            .wrapping_add(dst_y.wrapping_mul(dst_stride as u32))
            .wrapping_add(dst_x * dbpp as u32);
        let mut row = vec![0u8; out_w as usize * dbpp];
        // One texel as a little-endian word, for the packed path. `sbpp` is 2 or 4 there.
        let word = |buf: &[u8], at: usize| -> u32 {
            let mut v = 0u32;
            for k in 0..sbpp {
                v |= (buf[at + k] as u32) << (8 * k);
            }
            v
        };
        // THE SOURCE BLOCK IN ONE READ, not two per output row.
        //
        // MEASURED in the desktop browser on a football title: this handler was 3.3% of the busy
        // worker - three calls a frame, each reading its source two rows at a time. Every
        // `read_bytes` is an allocation and, in the browser, a crossing into guest memory, and
        // a 256-row downscale made 512 of each. With a positive stride the whole block is one
        // contiguous span, so it is read once and the rows are sliced out of it; a negative
        // stride keeps the per-row reads.
        let row_bytes = out_w as usize * 2 * sbpp;
        let span =
            (src_stride > 0).then(|| (2 * out_h as usize - 1) * src_stride as usize + row_bytes);
        let block = span.map(|n| ctx.read_bytes(s0, n));
        // The packed FORMAT this title measured - U4U4U4U4, four 4-bit fields - averaged four
        // fields at once in byte lanes (SWAR). Each lane sums four nibbles (at most 60), so no
        // lane carries into the next, and `(sum + 2) >> 2` masked to four bits is exactly the
        // per-field `(sum + 2) / 4` of `average_packed`.
        let u4x4 =
            packed.is_some() && transfer_kind(src_format) == 0x0001_0000 && sbpp == 2 && dbpp == 2;
        for y in 0..out_h {
            let (a_owned, b_owned);
            let (a, b): (&[u8], &[u8]) = match block.as_ref() {
                Some(blk) => {
                    let top = 2 * y as usize * src_stride as usize;
                    let bot = top + src_stride as usize;
                    (&blk[top..top + row_bytes], &blk[bot..bot + row_bytes])
                }
                None => {
                    let top = s0.wrapping_add(src_stride.wrapping_mul(2 * y as i32) as u32);
                    let bottom = top.wrapping_add(src_stride as u32);
                    a_owned = ctx.read_bytes(top, row_bytes);
                    b_owned = ctx.read_bytes(bottom, row_bytes);
                    (&a_owned, &b_owned)
                }
            };
            for x in 0..out_w as usize {
                let (left, right) = (x * 2 * sbpp, (x * 2 + 1) * sbpp);
                if u4x4 {
                    let h =
                        |buf: &[u8], at: usize| u32::from(buf[at]) | (u32::from(buf[at + 1]) << 8);
                    let out = average_u4x4([h(a, left), h(a, right), h(b, left), h(b, right)]);
                    row[x * 2] = out as u8;
                    row[x * 2 + 1] = (out >> 8) as u8;
                    continue;
                }
                match packed {
                    // Packed: average each BIT FIELD of the four texels and repack. The
                    // rounding is the byte path's `(sum + 2) / 4`, so the two agree on any
                    // value they can both represent.
                    Some(fields) => {
                        let out = average_packed(
                            fields,
                            [word(a, left), word(a, right), word(b, left), word(b, right)],
                        );
                        for k in 0..dbpp {
                            row[x * dbpp + k] = (out >> (8 * k)) as u8;
                        }
                    }
                    None => {
                        for c in 0..dbpp {
                            let sum = a[left + c] as u32
                                + a[right + c] as u32
                                + b[left + c] as u32
                                + b[right + c] as u32;
                            row[x * dbpp + c] = ((sum + 2) / 4) as u8;
                        }
                    }
                }
            }
            let d = d0.wrapping_add(dst_stride.wrapping_mul(y as i32) as u32);
            ctx.write_bytes(d, &row);
        }
    }
    transfer_notify(ctx, notification);
    ctx.ret(0);
}

/// Once per (reason, format pair): a transfer this engine does not move faithfully.
///
/// It reports success and copies NOTHING rather than guessing, because a scrambled
/// rectangle is a picture defect that reads like a shader bug, while an untouched
/// destination reads like what it is - and the line says which one is on screen.
/// The rectangle and strides of a refused transfer, printed once, so the layout a fix would
/// need can be read off real values instead of assumed. See the call site for why the copy is
/// refused rather than placed.
#[allow(clippy::too_many_arguments)]
pub(in crate::vita) fn report_transfer_geometry(
    width: u32,
    height: u32,
    src_x: u32,
    src_y: u32,
    src_stride: i32,
    dst_x: u32,
    dst_y: u32,
    dst_stride: i32,
    sbpp: usize,
    dbpp: usize,
) {
    if !crate::rtt_writeback::report_once(
        0x7467_0000_0000_0000 ^ ((width as u64) << 32) ^ height as u64,
    ) {
        return;
    }
    // If the destination stride DOES carry the image width, this is that width - the single
    // number a swizzled placement turns on. Printed beside the rectangle so the two can be
    // compared rather than one of them assumed.
    let dst_row_texels = if dbpp > 0 {
        dst_stride.unsigned_abs() / dbpp as u32
    } else {
        0
    };
    tracing::warn!(
        target: "vitars::gxm",
        rect = format_args!("{width}x{height}"),
        src_at = format_args!("{src_x},{src_y}"),
        dst_at = format_args!("{dst_x},{dst_y}"),
        src_stride,
        dst_stride,
        src_bpp = sbpp,
        dst_bpp = dbpp,
        dst_row_texels,
        dst_row_texels_is_pow2 = dst_row_texels.is_power_of_two(),
        "gxm transfer: the refused copy's GEOMETRY - if dst_stride carries the destination          IMAGE width then a swizzled placement is `morton_index(x, y, pw, ph)` over it, and          `dst_row_texels` is that width; that reading is NOT established and is why the copy          is refused rather than placed"
    );
}

pub(in crate::vita) fn report_transfer_unsupported(call: &str, reason: &str, src_format: u32, dst_format: u32) {
    report_transfer_unsupported_typed(call, reason, src_format, dst_format, None, None)
}

/// [`report_transfer_unsupported`] that also names the TYPE words.
///
/// # The deciding field has to be in the report
/// The layout refusal is decided by `src_type`/`dst_type`, and the report printed only the
/// FORMATS - so "a TILED or SWIZZLED layout" named neither WHICH layout nor WHICH SIDE carried
/// it, and the reader's next step was to go and add the field. A report that names a reason it
/// cannot evidence costs a round trip every time it fires.
pub(in crate::vita) fn report_transfer_unsupported_typed(
    call: &str,
    reason: &str,
    src_format: u32,
    dst_format: u32,
    src_type: Option<u32>,
    dst_type: Option<u32>,
) {
    let key = ((src_format as u64) << 32) ^ dst_format as u64 ^ ((reason.len() as u64) << 8);
    if crate::rtt_writeback::report_once(0x7472_0000_0000_0000 ^ key) {
        tracing::warn!(
            target: "vitars::gxm",
            call,
            src_format = format_args!("{src_format:#010x}"),
            dst_format = format_args!("{dst_format:#010x}"),
            src_type = format_args!("{:?}", src_type.map(|t| format!("{t:#010x}"))),
            dst_type = format_args!("{:?}", dst_type.map(|t| format!("{t:#010x}"))),
            src_layout = format_args!("{}", src_type.map_or("-", |t| transfer_layout_name(t))),
            dst_layout = format_args!("{}", dst_type.map_or("-", |t| transfer_layout_name(t))),
            "gxm transfer: {call} asks for {reason}, which this transfer engine does not \
             move - the destination is left UNTOUCHED and the call reports success, so \
             whatever reads that rectangle next sees STALE pixels rather than scrambled ones"
        );
    }
}





