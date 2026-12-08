//! SceSharedFb: the shared-framebuffer surface.

use super::*;

/// SceSharedFb: a system-mode homebrew draws straight into the shell's framebuffer
/// instead of owning display buffers. Here that framebuffer is two 960x544 RGBA8
/// buffers this engine allocates on first open; `sceSharedFbEnd` presents the one
/// the guest just drew, exactly as `sceDisplaySetFrameBuf` would.
const SHARED_FB_BYTES: u32 = 960 * 544 * 4;

pub(in crate::vita) fn shared_fb_open(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = match st.shared_fb {
        Some((uid, _, _)) if uid != 0 => uid,
        retained => {
            // Reuse a closed surface's allocation: galloc has no free, so
            // minting a fresh pair per reopen would leak guest heap.
            if let Some((_, base, _)) = retained {
                let uid = st.new_uid();
                st.shared_fb = Some((uid, base, 0));
                st.set_display_geometry(960, 544);
                ctx.ret(uid as u32);
                return;
            }
            let base = st.galloc(SHARED_FB_BYTES * 2, 0x1000);
            if base == 0 {
                // No framebuffer to hand out: an error the guest can see,
                // rather than a uid whose buffers are at address zero.
                ctx.ret(0x8002_0005);
                return;
            }
            let uid = st.new_uid();
            st.shared_fb = Some((uid, base, 0));
            st.set_display_geometry(960, 544);
            uid
        }
    };
    ctx.ret(uid as u32);
}

/// `cur` is the buffer the display is SHOWING (`curbuf`, +0x34); the guest draws the
/// other one, and `sceSharedFbEnd` presents that one and swaps `cur`.
fn shared_fb_write_info(ctx: &mut GuestCtx, base: u32, cur: u8, info: u32) {
    let w = |ctx: &mut GuestCtx, off: u32, v: u32| ctx.write_u32(info + off, v);
    for off in (0..0x58).step_by(4) {
        w(ctx, off, 0);
    }
    w(ctx, 0x00, base); // fb_base
    w(ctx, 0x04, SHARED_FB_BYTES); // fb_size
    w(ctx, 0x08, base + SHARED_FB_BYTES); // fb_base2
    w(ctx, 0x24, 960); // stride
    w(ctx, 0x28, 960); // width
    w(ctx, 0x2c, 544); // height
    w(ctx, 0x34, cur as u32); // curbuf: the buffer on screen; draw the other
    w(ctx, 0x48, 1); // vsync
}

/// int sceSharedFbBegin(SceUID fb, SceSharedFbInfo *info) / sceSharedFbGetInfo
pub(in crate::vita) fn shared_fb_info(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    let info = ctx.arg(1);
    match st.shared_fb {
        Some((u, base, cur)) if u == uid && info != 0 => {
            shared_fb_write_info(ctx, base, cur, info);
            ctx.ret(0);
        }
        _ => ctx.ret(0x8002_0005), // SCE_KERNEL_ERROR_INVALID_UID
    }
}

/// int sceSharedFbEnd(SceUID fb): the frame is finished; show it.
pub(in crate::vita) fn shared_fb_end(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    match st.shared_fb {
        Some((u, base, cur)) if u == uid => {
            // The guest drew the buffer that was NOT on screen; show it and swap.
            let drawn = if cur == 0 {
                base + SHARED_FB_BYTES
            } else {
                base
            };
            st.shared_fb = Some((u, base, cur ^ 1));
            st.resolve_at_flip(ctx);
            st.present_display_buffer(ctx, drawn, 960, 0, 960, 544);
            // The shared framebuffer's End is the title's flip: pace it to the scanout
            // exactly as `sceGxmDisplayQueueAddEntry` does (see `pace_flip`), which is
            // also what arranges the wake the scheduler's frame boundary expects.
            if st.is_preemptive() {
                st.pace_flip(1_000_000 / 60);
            }
            ctx.ret(0);
        }
        _ => ctx.ret(0x8002_0005),
    }
}

/// int sceSharedFbClose(SceUID fb)
pub(in crate::vita) fn shared_fb_close(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    if matches!(st.shared_fb, Some((u, _, _)) if u == uid) {
        // Closed is closed: a later End/Begin on this uid is invalid. The
        // allocation is retained under uid 0 for reuse on reopen.
        if let Some((_, base, _)) = st.shared_fb {
            st.shared_fb = Some((0, base, 0));
        }
        ctx.ret(0);
    } else {
        ctx.ret(0x8002_0005);
    }
}
