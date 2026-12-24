use super::*;
use super::super::gxmctx;
use crate::host_calls::{GuestCtx, VitaState};
use crate::hostcall;
use crate::software_rasterizer::f32_to_half;
use vitars_shader::ParamType;


/// int sceGxmBeginScene(context, flags, renderTarget, validRegion,
///     vertexSyncObject, fragmentSyncObject, colorSurface, depthStencil) -- 8 args.
pub(in crate::vita) fn begin_scene(ctx: &mut GuestCtx, st: &mut VitaState) {
    let depth_stencil = ctx.arg(7);
    let depth = read_depth_stencil_surface(ctx, depth_stencil);
    begin_scene_with_depth(ctx, st, depth_stencil, depth);
}

/// int sceGxmBeginSceneEx(context, flags, renderTarget, validRegion, vertexSyncObject,
///     fragmentSyncObject, colorSurface, loadDepthStencilSurface, storeDepthStencilSurface)
///     -- 9 args, 5 of them on the stack.
///
/// [`begin_scene`] with the depth/stencil surface split in two: the scene LOADS from one and
/// STORES to the other. Everything else - the arguments it shares with `sceGxmBeginScene`, at
/// the same positions, and every per-scene reset - is that call's, run through the same body.
///
/// The scene carries ONE depth surface (a later pass that samples this scene's depth names
/// the address it was stored to), so the two are folded into the one they describe:
/// - Only one given: that surface, with the force bit of the half that was NOT given cleared
///   - no load surface means nothing is loaded, no store surface means nothing is kept.
/// - Both given over the same depth/stencil memory: the store surface (it is where the result
///   lands), with the load surface's FORCE_LOAD in place of its own.
/// - Both given over DIFFERENT memory: still the store surface, with the load surface's
///   FORCE_LOAD - and the scene then loads from the STORE surface's memory, not the load
///   surface's, which is not what the console does. The renderer has one depth address per
///   scene; [`report_split_depth_load`] says so out loud whenever a scene asks for it.
pub(in crate::vita) fn begin_scene_ex(ctx: &mut GuestCtx, st: &mut VitaState) {
    let (load_ptr, store_ptr) = (ctx.arg(7), ctx.arg(8));
    let load = read_depth_stencil_surface(ctx, load_ptr);
    let store = read_depth_stencil_surface(ctx, store_ptr);
    let (depth, named) = merge_load_store_depth(load, store);
    if let (Some(l), Some(s)) = (load, store)
        && l.zls_control & DS_FORCE_LOAD_MASK != 0
        && (l.depth_addr, l.stencil_addr) != (s.depth_addr, s.stencil_addr)
    {
        report_split_depth_load(l.depth_addr, s.depth_addr);
    }
    begin_scene_with_depth(ctx, st, if named { store_ptr } else { load_ptr }, depth);
}

/// The one depth surface a `sceGxmBeginSceneEx` scene carries, from its load and store
/// surfaces (see [`begin_scene_ex`]), and whether it is the STORE surface's.
pub(in crate::vita) fn merge_load_store_depth(
    load: Option<crate::capture::DepthSurface>,
    store: Option<crate::capture::DepthSurface>,
) -> (Option<crate::capture::DepthSurface>, bool) {
    match (load, store) {
        (None, None) => (None, false),
        (Some(mut l), None) => {
            l.zls_control &= !DS_FORCE_STORE_MASK;
            (Some(l), false)
        }
        (None, Some(mut s)) => {
            s.zls_control &= !DS_FORCE_LOAD_MASK;
            (Some(s), true)
        }
        (Some(l), Some(mut s)) => {
            s.zls_control =
                (s.zls_control & !DS_FORCE_LOAD_MASK) | (l.zls_control & DS_FORCE_LOAD_MASK);
            // Over different memory the scene starts from the LOAD surface's depth and leaves
            // its own in the store surface's - the renderer loads from `load_addr`.
            if l.depth_addr != s.depth_addr {
                s.load_addr = l.depth_addr;
            }
            (Some(s), true)
        }
    }
}

/// Say - once per pair of addresses - that a `sceGxmBeginSceneEx` scene loads its depth from
/// one surface and stores it to another (see [`begin_scene_ex`]). A status line: the renderer
/// serves it (`RenderScene::depth_load_addr`).
pub(in crate::vita) fn report_split_depth_load(load_addr: u32, store_addr: u32) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<(u32, u32)>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if g.get_or_insert_with(HashSet::new).insert((load_addr, store_addr)) {
        tracing::info!(
            target: "vitars::status",
            "sceGxmBeginSceneEx: the scene LOADS depth from {load_addr:#x} and STORES it to \
             {store_addr:#x}"
        );
    }
}

/// The body [`begin_scene`] and [`begin_scene_ex`] share: everything after the depth surface
/// is decided. `depth_stencil` is the guest pointer that surface was read from, for reports.
pub(in crate::vita) fn begin_scene_with_depth(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    depth_stencil: u32,
    depth: Option<crate::capture::DepthSurface>,
) {
    let render_target = ctx.arg(2);
    let valid_region = ctx.arg(3);
    let color_surface = ctx.arg(6);
    // Resolve from the struct's own contents first (survives a copy), then from the
    // address table (covers a surface whose bytes a title has since overwritten).
    // `resolve_color_surface` also merges in the sticky gamma mode, which the 32-byte guest
    // struct cannot carry - and the scene's target is exactly where it has to arrive.
    let mut color = resolve_color_surface(ctx, st, color_surface);
    let surface_extent = color.as_ref().map(|c| (c.width, c.height));
    // The RENDER TARGET carries the extent this scene rasterizes into; the colour
    // surface only says where the pixels land. Taking the extent from the surface
    // works for the display buffers (a title initialises those with the real size)
    // and fails silently for render-to-texture, where a title may fill the surface
    // struct from a template: this one begins a 20,160-triangle pass on a 1024x1024
    // target through a colour surface initialised 1x1, and reading the surface made
    // that whole pass a single pixel. Where both are known the render target wins.
    if let (Some(c), Some((w, h))) = (color.as_mut(), st.render_target_extent(render_target))
        && w != 0
        && h != 0
        && (c.width, c.height) != (w, h)
    {
        tracing::debug!(
            target: "vitars::gxm",
            surface = format_args!("{color_surface:#x}"),
            surface_extent = format_args!("{}x{}", c.width, c.height),
            target_extent = format_args!("{w}x{h}"),
            "beginScene: taking the scene extent from the render target, not the \
             colour surface"
        );
        c.width = w;
        c.height = h;
    }
    if color.is_none() {
        tracing::debug!(
            target: "vitars::gxm",
            surface = format_args!("{color_surface:#x}"),
            "beginScene with an unrecognised colour surface - this scene's render target is \
             unknown, so a later pass sampling it cannot be chained to it"
        );
    }
    // Which RENDER TARGET this scene rasterises through, next to the SCALE MODE its colour
    // surface asks for. The two are one setting, not two: MSAA_DOWNSCALE means "rasterise at
    // 2x2 the stored resolution", which only makes sense against a multisampled target, and a
    // title that copies one surface template into several passes can pair them wrongly. Neither
    // fact is visible in the frame, and reading either alone has already produced a wrong
    // conclusion here.
    report_scene_target(
        color.as_ref().map(|c| c.data_addr).unwrap_or(0),
        render_target,
        st.render_target_extent(render_target),
        color.as_ref().map(|c| c.scale_mode).unwrap_or(0),
    );
    report_scene_extent_sources(
        color.as_ref().map(|c| c.data_addr).unwrap_or(0),
        surface_extent,
        st.render_target_extent(render_target),
        read_valid_region(ctx, valid_region),
        color.as_ref().map(|c| (c.width, c.height)),
    );
    report_scene_depth(
        color.as_ref().map(|c| c.data_addr).unwrap_or(0),
        color_surface,
        depth_stencil,
        depth,
    );
    // The render target's extent travels with the scene. It is the only statement of size a
    // COLOUR-LESS pass has - see `capture::Scene::target_extent`.
    let target_extent = st
        .render_target_extent(render_target)
        .filter(|(w, h)| *w != 0 && *h != 0);
    // A REGION CLIP BELONGS TO THE TARGET IT WAS STATED FOR. RESET IT HERE.
    //
    // `sceGxmSetRegionClip`'s rectangle is in the CURRENT render target's pixels, so a
    // rectangle set while one target was bound is not a statement about the next one. This
    // engine keeps the clip in the GXM context struct, where it survives the scene change, and
    // that has now produced the same user-visible defect on one title TWICE:
    //
    //   * the title paginates a 1024x512 atlas through 128x128 region clips, then draws its
    //     FIGHT into a 640x368 display surface. Inheriting `0,0 .. 1023,127` scissored the frame
    //     to its top 128 rows - a hard horizontal line two thirds up.
    //   * the same title, returning to its main screen after an interrupted attract fight,
    //     inherits `384,384 .. 511,511`. On a 960x544 surface that rectangle FITS, so the
    //     "a rectangle that does not fit was not written for this target" guard in
    //     `gpu::RegionClip::rect_in` cannot see it, and the whole main screen comes back as a
    //     128x128 window of picture in a flat field of clear colour. MEASURED at f003040 and
    //     every frame for 450 after it; the user's report was "mostly grey coming back from a
    //     fight".
    //
    // The fit test was the approximation of this rule; this is the rule. It is applied here
    // rather than beside the clip's own setter because `SET_REGION_CLIP` has an INLINE form
    // that writes the context words without ever entering a handler - `beginScene` does not,
    // so it is the one place that sees every scene change.
    //
    // `VITARS_REGION_CLIP_SCENE=0` is the arm back.
    // Cached: read per SCENE (hundreds a frame on some titles), and a knob read is a lock, a map
    // lookup and an environment probe.
    static REGION_CLIP_SCENE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *REGION_CLIP_SCENE.get_or_init(|| {
        crate::knobs::var("VITARS_REGION_CLIP_SCENE")
            .ok()
            .as_deref()
            != Some("0")
    }) {
        let context = ctx.arg(0);
        gxmctx::set(ctx, context, gxmctx::off::REGION_CLIP_MODE, 0); // SCE_GXM_REGION_CLIP_NONE
        for i in 0..4 {
            gxmctx::set(ctx, context, gxmctx::off::REGION_CLIP + i * 4, 0);
        }
    }
    // SO IS THE VIEWPORT: `sceGxmBeginScene` RESETS IT TO COVER THE WHOLE TARGET.
    //
    // The scene starts from offset = scale = extent/2 in x and y (y negated) and z 0.5/0.5,
    // the extent being the valid region's max + 1 when one is passed and the render target's
    // otherwise. The ENABLE mode is not touched - it is the one part of this state that carries
    // across scenes. MEASURED on a title that renders its shadow atlas through quadrant
    // viewports and then draws its whole world and its display composite without setting one:
    // inheriting the last quadrant put the world into a 336x384 corner of its 720x408 target
    // and the composite into a 360x32 strip at the bottom of the screen.
    //
    // `VITARS_VIEWPORT_SCENE=0` is the arm back.
    static VIEWPORT_SCENE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *VIEWPORT_SCENE
        .get_or_init(|| crate::knobs::var("VITARS_VIEWPORT_SCENE").ok().as_deref() != Some("0"))
    {
        // The region is `{ xMax, yMax }` - EIGHT bytes (see `read_valid_region`). This read
        // used to take words 2 and 3 of a sixteen-byte `{ xMin, yMin, xMax, yMax }` that does not
        // exist, i.e. whatever followed the struct in the guest's memory. MEASURED on a racing
        // title's campaign map: the words past its region were zero, every scene drawn without
        // a viewport of its own got a 1x1 one, and the whole 3D map behind the menu was black.
        let region_max = read_valid_region(ctx, valid_region)
            .filter(|&(x, y)| x < 4096 && y < 4096)
            .map(|(x, y)| (x + 1, y + 1));
        if let Some((w, h)) = region_max
            .or(target_extent)
            .or(surface_extent)
            .filter(|&(w, h)| w != 0 && h != 0)
        {
            let (hw, hh) = (w as f32 / 2.0, h as f32 / 2.0);
            let context = ctx.arg(0);
            for (i, v) in [hw, hw, hh, -hh, 0.5, 0.5].iter().enumerate() {
                gxmctx::set(
                    ctx,
                    context,
                    gxmctx::off::VIEWPORT + i as u32 * 4,
                    v.to_bits(),
                );
            }
        }
    }
    st.begin_scene(
        ctx,
        color,
        depth,
        multisample_mode_of(render_target),
        target_extent,
    );
    ctx.ret(0);
}

/// Read a `SceGxmDepthStencilSurface` out of guest memory, or `None` for a null pointer.
///
/// The struct's layout IS published (see the constants above), so this reads the guest's own
/// fields rather than consulting a side table - which also means it survives the guest copying
/// the struct, exactly as the setters above assume.
pub(in crate::vita) fn read_depth_stencil_surface(
    ctx: &mut GuestCtx,
    surface: u32,
) -> Option<crate::capture::DepthSurface> {
    if surface == 0 {
        return None;
    }
    Some(crate::capture::DepthSurface {
        zls_control: ctx.read_u32(surface + DS_ZLS_CONTROL),
        depth_addr: ctx.read_u32(surface + DS_DEPTH_DATA),
        stencil_addr: ctx.read_u32(surface + DS_STENCIL_DATA),
        background_depth: ctx.read_u32(surface + DS_BACKGROUND_DEPTH),
        background_control: ctx.read_u32(surface + DS_BACKGROUND_CONTROL),
        load_addr: 0,
    })
}

/// Report - once per distinct (colour target, render target) pairing - which render target a
/// scene rasterises through, its extent and multisample mode, and the scale mode the colour
/// surface asks for. See the call site for why those belong on one line.
pub(in crate::vita) fn report_scene_target(
    color_addr: u32,
    render_target: u32,
    extent: Option<(u32, u32)>,
    scale_mode: u32,
) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    // The EXTENT is in the key as well as the pairing: the same colour buffer goes through the
    // same render target at two different sizes over a run (a 1x1 dummy while a title is
    // loading, its real size in play), and a pairing-only dedup prints the boot one and hides
    // the one the frame is actually built from.
    // NOT the addresses: a title that creates a fresh render target for a fresh colour buffer
    // every frame (text and sprite caches) would print this line every frame, and the panel
    // that keeps 96 status lines would hold nothing else. The fact is the SHAPE - extent,
    // multisample mode, scale mode; the address printed is the first sighting's.
    static SEEN: Mutex<Option<HashSet<(u32, u32, u32, u32)>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let (w, h) = extent.unwrap_or((0, 0));
    if !g.get_or_insert_with(HashSet::new).insert((
        w,
        h,
        multisample_mode_of(render_target),
        scale_mode,
    )) {
        return;
    }
    tracing::info!(
        target: "vitars::status",
        "gxm scene target: colour {color_addr:#x} rasterises through render target \
         {render_target:#x} ({w}x{h}, multisample {}) with colour scale mode {scale_mode}{}",
        multisample_mode_of(render_target),
        if scale_mode == 1 && multisample_mode_of(render_target) == 0 {
            "  <-- MSAA_DOWNSCALE on a target we read as NOT multisampled: one of those two \
             readings is wrong, and until it is settled the resolution this pass really \
             rasterises at is UNKNOWN"
        } else {
            ""
        }
    );
}

/// `SceGxmValidRegion { unsigned int xMax; unsigned int yMax; }` - `sceGxmBeginScene`'s
/// argument 3, the sub-rectangle of the render target this scene is allowed to touch.
/// `None` for the null pointer, which is what a title passes to mean "the whole target".
pub(in crate::vita) fn read_valid_region(ctx: &mut GuestCtx, valid_region: u32) -> Option<(u32, u32)> {
    if valid_region == 0 {
        return None;
    }
    Some((ctx.read_u32(valid_region), ctx.read_u32(valid_region + 4)))
}

/// Report - once per colour target - every INDEPENDENT statement of this scene's extent next to
/// the one we ended up rasterising at.
///
/// Three sources describe it and they can disagree: the colour surface's own width/height, the
/// render target's, and `sceGxmBeginScene`'s `validRegion`. Reading any one alone has already
/// produced a wrong answer here (a 1024x1024 pass came through a surface initialised 1x1), and
/// the current open question on one retail title is a world pass that lands at 960x544 while
/// BOTH the surface and the target read 1x1 - which no single-source reading can explain. Only
/// printing all of them together says which one the frame is actually built from.
pub(in crate::vita) fn report_scene_extent_sources(
    color_addr: u32,
    surface: Option<(u32, u32)>,
    target: Option<(u32, u32)>,
    valid_region: Option<(u32, u32)>,
    used: Option<(u32, u32)>,
) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    // Keyed on the VALUES, not just the address. A title reuses one colour buffer for a 1x1
    // dummy pass during boot and for its 960x544 world pass in play, and a per-address dedup
    // reports only the first - which reads as "that pass is 1x1" for the whole run and sent a
    // session hunting an extent bug that does not exist.
    #[allow(clippy::type_complexity)]
    // ...and NOT on the address at all: a fresh colour buffer every frame is the same fact
    // every frame (see `report_scene_target`).
    static SEEN: Mutex<
        Option<
            HashSet<(
                Option<(u32, u32)>,
                Option<(u32, u32)>,
                Option<(u32, u32)>,
                Option<(u32, u32)>,
            )>,
        >,
    > = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g
        .get_or_insert_with(HashSet::new)
        .insert((surface, target, valid_region, used))
    {
        return;
    }
    let fmt = |e: Option<(u32, u32)>| match e {
        Some((w, h)) => format!("{w}x{h}"),
        None => "(none)".to_string(),
    };
    tracing::info!(
        target: "vitars::status",
        "gxm scene extent: colour {color_addr:#x} surface={} target={} validRegion={} -> \
         RASTERISED AT {}",
        fmt(surface),
        fmt(target),
        fmt(valid_region),
        fmt(used)
    );
}

/// Report - once per distinct (colour target, depth surface) pairing - where a scene puts its
/// depth.
///
/// This is the fact that tells a later pass sampling a depth buffer apart from one sampling a
/// colour buffer, and the two are allocated close enough together that an address-range match
/// silently resolves the wrong one. Printing the pairing makes that visible in any run.
pub(in crate::vita) fn report_scene_depth(
    color_addr: u32,
    color_surface: u32,
    depth_stencil: u32,
    depth: Option<crate::capture::DepthSurface>,
) {
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<std::collections::HashSet<(u32, u32, bool, bool, u32, u32)>>> =
        OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
    let d = depth.unwrap_or_default();
    // Keyed on the CONFIGURATION, not the addresses - a title with a fresh colour buffer
    // every frame is the same fact every frame. The depth's OFFSET from the colour buffer is
    // what the anomaly below is measured against, so it is the key's stand-in for both.
    let key = (
        d.zls_control,
        d.background_depth,
        d.depth_addr != 0,
        d.stencil_addr != 0,
        d.depth_addr.wrapping_sub(color_addr),
        d.stencil_addr.wrapping_sub(color_addr),
    );
    if seen.insert(key) {
        // The STRUCT addresses too, not just the pixel addresses they hold. On one retail racer
        // a scene reports its colour at `0x89204aa0` and its depth 256 bytes later, for buffers
        // that are two megabytes each - so they cannot both be where they say they are, and the
        // next question is always "were those pointers read out of the right structs". Only the
        // struct addresses let a `VITARS_PEEK` answer it. (A well-formed pass in the same
        // frame puts its depth just PAST its colour buffer, which is what the anomaly is
        // measured against.)
        tracing::info!(
            target: "vitars::status",
            "gxm scene depth: colour {color_addr:#x} (surface struct {color_surface:#x}) renders \
             depth into {:#x} (stencil {:#x}, zlsControl {:#010x}, background {}, depthStencil \
             struct {depth_stencil:#x})",
            d.depth_addr,
            d.stencil_addr,
            d.zls_control,
            f32::from_bits(d.background_depth)
        );
    }
}

/// int sceGxmEndScene(context, const SceGxmNotification *vertexNotification,
///     const SceGxmNotification *fragmentNotification)
///
/// Ending the scene is where the GPU's work for it finishes, so it is also where the
/// two optional notifications are signalled and where an occlusion query's counts land
/// in the guest's visibility buffer. All of that is synchronous here, which is why
/// `sceGxmNotificationWait` never actually has to wait.
pub(in crate::vita) fn end_scene(ctx: &mut GuestCtx, st: &mut VitaState) -> crate::SvcOutcome {
    // Before the scene is folded: did the guest write any watched vertex window between its
    // draw call and here? See `STREAM_WATCH` - a no-op without `VITARS_DUMP_STREAM_BYTES`.
    st.report_stream_rewrites(ctx);
    // `VITARS_MEM_DUMP` fires here as well as on the draw path. Its other site hangs off a
    // draw's UNIFORM WINDOW capture, which never runs on a title whose draws carry no window -
    // and a movie player's two draws carry none, so the knob silently did nothing on exactly
    // the run that needed it. Every title that renders at all reaches END SCENE.
    st.dump_guest_ranges_now(ctx);
    // The draws' geometry is NOT read here: the scene keeps its read descriptions and the
    // bytes are taken at the guest's GPU wait or at its flip, whichever comes first - see
    // `VitaState::resolve_deferred_geometry` for the crowd that made EndScene too early.
    st.end_scene();
    // What the target's memory holds NOW, at submission: the bytes its write-back may replace.
    // See `rtt_writeback::note_scene_submitted`.
    if let Some(c) = st.capture.scenes.last().and_then(|s| s.color) {
        crate::rtt_writeback::note_scene_submitted(&st.capture.scenes, &c, &mut |a, n| ctx.read_bytes(a, n));
    }
    st.flush_visibility(ctx);
    let (vertex_notification, fragment_notification) = (ctx.arg(1), ctx.arg(2));
    // The scene remembers its notifications: a `sceGxmNotificationWait` on one of them is
    // a wait for THIS scene's GPU work, and completes it - see `notification_wait`.
    let read = |ctx: &mut GuestCtx, n: u32| {
        (n != 0)
            .then(|| (ctx.read_u32(n), ctx.read_u32(n + 4)))
            .filter(|(a, _)| *a != 0)
    };
    let recorded = [
        read(ctx, vertex_notification),
        read(ctx, fragment_notification),
    ];
    if let Some(scene) = st.capture.scenes.last_mut() {
        scene.notifications = recorded;
    }
    signal_notification(ctx, vertex_notification);
    signal_notification(ctx, fragment_notification);
    ctx.ret(0);
    crate::SvcOutcome::Continue
}

/// Write a `SceGxmNotification`'s `value` through its `address`, which is what the GPU
/// does when the work the notification was attached to completes. `{ volatile unsigned
/// int *address; unsigned int value; }`, per vitasdk `gxm.h`.
pub(in crate::vita) fn signal_notification(ctx: &mut GuestCtx, notification: u32) {
    if notification == 0 {
        return;
    }
    let address = ctx.read_u32(notification);
    let value = ctx.read_u32(notification + 4);
    if address != 0 {
        ctx.write_u32(address, value);
    }
}

/// int sceGxmMidSceneFlush(SceGxmContext *context, unsigned int flags,
///     SceGxmSyncObject *vertexSyncObject, const SceGxmNotification *vertexNotification)
///
/// Kicks the vertex processing of every draw made so far in the open scene, so the title can
/// reuse that vertex memory once `vertexNotification` fires - the scene itself carries on.
/// Here the promise is kept literally: the scene is split where it stands
/// (`VitaState::split_open_scene`), the half already drawn has its geometry READ now, and
/// only then is the notification signalled - so a title that waits on it and rewrites its
/// vertex buffers cannot reach draws whose bytes are still to be taken. Outside a scene it is
/// `SCE_GXM_ERROR_NOT_WITHIN_SCENE`, the error a draw outside one gets.
pub(in crate::vita) fn mid_scene_flush(ctx: &mut GuestCtx, st: &mut VitaState) {
    let notification = ctx.arg(3);
    if st.split_open_scene() {
        st.resolve_deferred_geometry(ctx);
        signal_notification(ctx, notification);
        ctx.ret(0);
    } else {
        ctx.ret(SCE_GXM_ERROR_NOT_WITHIN_SCENE as u32);
    }
}

/// `int sceGxmWaitEvent(void)`
///
/// **NO PROTOTYPE FOR THIS CALL IS PUBLISHED.** The vitasdk NID database names it and stops
/// there; `psp2/gxm.h` does not declare it and neither wiki has a page. What IS established
/// is the shape of the family it belongs to: GXM's other waits (`sceGxmFinish`,
/// `sceGxmNotificationWait`, `sceGxmDisplayQueueFinish`) all block the caller until GPU work
/// already submitted has completed, and return `0`.
///
/// Here every scene completes SYNCHRONOUSLY at `sceGxmEndScene` - which is the same fact
/// [`notification_wait`] rests on - so by the time a title can call this, there is no
/// outstanding GPU work for an event to be raised about, and the wait is over before it
/// starts.
///
/// It still gives up the CPU. A wait that has nothing to wait for is a kernel entry on
/// hardware, and a title polling this in a loop with the immediate return would spin against
/// whichever of its own threads it is really waiting for - the failure `sceDisplayWaitSetFrameBuf`
/// already hit here (34.3 million thread resumes to reach frame 3). Rescheduling costs
/// nothing when the caller is alone and is the difference when it is not.
pub(in crate::vita) fn wait_event(ctx: &mut GuestCtx, st: &mut VitaState) -> crate::SvcOutcome {
    st.geometry_sync_point(ctx);
    ctx.ret(0);
    if st.is_preemptive() {
        crate::SvcOutcome::Reschedule
    } else {
        crate::SvcOutcome::Continue
    }
}

/// int sceGxmNotificationWait(const SceGxmNotification *notification)
///
/// Block until `*notification->address == notification->value`. Every scene signals its
/// notifications at `sceGxmEndScene`, so the value is already there and this returns at
/// once - but the wait is also the guest's promise that the scene carrying the notification
/// has been RENDERED, so that scene (and everything the frame ended before it) is completed
/// here, with its CPU-readable targets written back. See [`complete_scenes_through`].
///
/// A notification that is NOT already signalled means it was never attached to a scene
/// that ended - waiting for it would hang forever, so it is signalled here instead, and
/// reported, because a wait that silently returns without its condition holding is the
/// kind of thing that surfaces thousands of frames away.
pub(in crate::vita) fn notification_wait(ctx: &mut GuestCtx, st: &mut VitaState) -> crate::SvcOutcome {
    let notification = ctx.arg(0);
    let address = ctx.read_u32(notification);
    let value = ctx.read_u32(notification + 4);
    let carrier = st
        .capture
        .scenes
        .iter()
        .rposition(|s| s.notifications.contains(&Some((address, value))));
    let blocked = match carrier {
        Some(i) if !st.capture.scenes[i].completed_early => complete_scenes_through(ctx, st, i + 1),
        _ => {
            st.geometry_sync_point(ctx);
            false
        }
    };
    if address != 0 && ctx.read_u32(address) != value {
        tracing::warn!(
            target: "vitars::gxm",
            address = format_args!("{address:#x}"),
            value,
            "notificationWait on a notification no ended scene signalled - signalling it \
             here rather than waiting forever"
        );
        ctx.write_u32(address, value);
    }
    ctx.ret(0);
    if blocked {
        crate::SvcOutcome::Block
    } else {
        crate::SvcOutcome::Continue
    }
}

/// void sceGxmSetVertexProgram(context, vertexProgram)
///
/// Stores the HANDLE in the context block. Resolving it to a `SceGxmProgram *` header is
/// the reader's job (`VitaState::bound_vertex_program`), which moves that lookup from once
/// per bind to once per draw and leaves this call as one guest store - the shape an inline
/// form can take over. See [`gxmctx`].
#[hostcall]
pub(in crate::vita) fn set_vertex_program(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    vertex_program: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::VERTEX_PROGRAM, vertex_program);
    0
}

/// void sceGxmSetFragmentProgram(context, fragmentProgram)
///
/// As [`set_vertex_program`]: the handle goes in the block and the header + blend state are
/// derived from it at draw time. The blend equation is baked into the fragment program at
/// creation (see [`crate::capture::BlendState`]), so it is a pure function of this handle
/// and needs no separate record.
#[hostcall]
pub(in crate::vita) fn set_fragment_program(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    fragment_program: u32,
) -> i32 {
    gxmctx::set(
        ctx,
        context,
        gxmctx::off::FRAGMENT_PROGRAM,
        fragment_program,
    );
    0
}

/// int sceGxmReserveVertexDefaultUniformBuffer(context, void **uniformBuffer)
/// Hand back a real guest buffer AND bind it as the vertex uniform source, so the
/// uniforms the guest writes into it (its MVP and friends, on the direct draw path)
/// are captured at draw time - see [`VitaState::reserve_vertex_uniform_buffer`].
pub(in crate::vita) fn reserve_vertex_uniforms(ctx: &mut GuestCtx, st: &mut VitaState) {
    let out = ctx.arg(1);
    let buf = st.reserve_vertex_uniform_buffer(ctx);
    ctx.write_u32(out, buf);
    ctx.ret(0);
}

/// int sceGxmReserveFragmentDefaultUniformBuffer(context, void **uniformBuffer)
/// Hand back a real guest buffer for the fragment stage's default uniforms so a guest
/// read-back is faithful. The software/GPU renderers reproduce a draw from the vertex
/// transform + textures and do not consume fragment default uniforms, so this buffer
/// is allocated but not bound as a capture source.
pub(in crate::vita) fn reserve_fragment_uniforms(ctx: &mut GuestCtx, st: &mut VitaState) {
    let out = ctx.arg(1);
    let buf = st.reserve_fragment_uniform_buffer(ctx);
    ctx.write_u32(out, buf);
    ctx.ret(0);
}

/// int sceGxmSetUniformDataF(void *uniformBuffer, const SceGxmProgramParameter
///     *parameter, unsigned int componentOffset, unsigned int componentCount,
///     const float *sourceData)  -- 5 args (1 on the stack).
pub(in crate::vita) fn set_uniform_data_f(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uniform_buffer = ctx.arg(0);
    let parameter = ctx.arg(1);
    let component_offset = ctx.arg(2);
    let component_count = ctx.arg(3);
    let source = ctx.arg(4);

    // `componentOffset` is relative to the PARAMETER, not to the buffer: where the parameter
    // itself starts is its `resource_index`, which for a UNIFORM is its 4-byte-register offset
    // into the default uniform buffer. Ignoring the parameter argument (as this once did) writes
    // every uniform at the top of the buffer, so any program whose second uniform is not at
    // register 0 reads a value the guest never put there - and the shader that multiplies by it
    // paints black without any error. The record layout is the parameter table's own (16 bytes:
    // name_rel, packed, array_size, resource_index), so the index is at +12.
    // The field is signed on disk, and only a non-negative register offset can name a slot in
    // this buffer - anything else is a record we are not reading correctly, so fall back to the
    // top of the buffer rather than write at a wild offset.
    let base = match parameter {
        0 => 0,
        p => (ctx.read_u32(p + 12) as i32).max(0) as u32,
    };
    // The parameter's own declared TYPE decides how wide a component is in the buffer. A
    // half-float uniform packs TWO components per 4-byte register, and the shader reads it
    // back that way - so writing one 4-byte float per component both puts every component at
    // the wrong offset AND stores a bit pattern the shader will unpack as two halves. That
    // is a silent corruption of every uniform after the first, which is why the width comes
    // from the record rather than being assumed. The record layout is the parameter table's
    // own 16 bytes (name_rel, packed, array_size, resource_index), and the type is the second
    // nibble of `packed` - the same field `SceGxmProgramParameter` reflection reads.
    let half = parameter != 0
        && matches!(
            ParamType::from_bits(((ctx.read_u32(parameter + 4) >> 4) & 0xf) as u8),
            ParamType::F16
        );
    // ONE read of the source and ONE write of the destination run, not a word each. Every
    // guest access from the host is a boundary crossing in the browser, and the sampled
    // host-call table read this handler at w25 per call, ~120 calls a frame on a football
    // title - a matrix at a time, sixteen reads and sixteen writes for 64 bytes.
    // The source snapshot is the one allocation left: it is what makes
    // an overlapping source/destination copy read the old bytes, and
    // the non-half path writes it straight through. Components past a
    // short source read as zero, exactly as the materialised values
    // did - `src_component` is that rule, shared by every consumer below.
    let n = component_count as usize;
    let src = ctx.read_bytes(source, n * 4);
    let src_component = |i: usize| {
        src.get(i * 4..i * 4 + 4)
            .map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    // Faithful copy into the reserved buffer (in case the guest reads it back, and because a
    // recompiled shader reads this buffer verbatim).
    let first = base * if half { 2 } else { 1 } + component_offset;
    if half {
        // Two halves per register: read-modify-write the run so a partial update (the common
        // `componentOffset` case) does not clear a neighbouring half - the run's words are read
        // once, merged, and written once.
        if n > 0 {
            let lo_word = first / 2;
            let hi_word = (first + n as u32 - 1) / 2;
            let addr = uniform_buffer + lo_word * 4;
            let mut words = ctx.read_bytes(addr, ((hi_word - lo_word + 1) * 4) as usize);
            for i in 0..n {
                let component = first + i as u32;
                let at = ((component / 2 - lo_word) * 4) as usize;
                let h = f32_to_half(src_component(i)).to_le_bytes();
                if at + 4 <= words.len() {
                    let half_at = at + if component.is_multiple_of(2) { 0 } else { 2 };
                    words[half_at..half_at + 2].copy_from_slice(&h);
                }
            }
            ctx.write_bytes(addr, &words);
        }
    } else {
        // The source bytes ARE the destination bytes (a component is
        // one f32 word either side), so they go straight through; a
        // short source's missing tail is the zeros the materialised
        // values used to supply, bounded by what guest memory can
        // actually receive.
        let dest = uniform_buffer + first * 4;
        // A source ending mid-component supplies that component as
        // zero whole, as the materialised values did; only whole
        // components copy through.
        let whole = src.len() & !3;
        ctx.write_bytes(dest, &src[..whole]);
        if whole < n * 4 && dest >= ctx.base {
            let limit = u64::from(ctx.base) + ctx.mem.len() as u64;
            let writable = limit.saturating_sub(u64::from(dest)) as usize;
            let mut tail = (n * 4).min(writable).saturating_sub(whole);
            let mut at = dest.wrapping_add(whole as u32);
            while tail > 0 {
                let chunk = tail.min(64);
                ctx.write_bytes(at, &[0u8; 64][..chunk]);
                at = at.wrapping_add(chunk as u32);
                tail -= chunk;
            }
        }
    }
    report_uniform_write(
        ctx,
        uniform_buffer,
        parameter,
        base,
        component_offset,
        half,
        &src,
        n,
        source,
    );
    tracing::trace!(
        target: "vitars::gxm",
        buffer = format_args!("{uniform_buffer:#x}"),
        parameter = format_args!("{parameter:#x}"),
        base,
        component_offset,
        component_count,
        half,
        "setUniformDataF"
    );
    if half {
        st.set_uniform_halves(ctx, base * 2 + component_offset, &src, n);
    } else {
        st.set_uniforms(ctx, base + component_offset, &src, n);
    }
    ctx.ret(0);
}

/// `VITARS_UNIFORM_WATCH=<hex address>|<parameter name substring>[,...]`: report every
/// `sceGxmSetUniformDataF` that lands on one of those addresses OR writes a parameter whose
/// name matches, with the values the guest passed and the word left behind.
///
/// A name is usually the right handle. The uniform block a title bakes a material into is
/// heap, so its address moves between runs, and by the time a wrong value is noticed - in a
/// frame - the address is all that is left of it; the NAME is stable and is what the question
/// was actually about.
///
/// A guest-store watchpoint cannot see this. `sceGxmSetUniformDataF` takes an arbitrary buffer
/// pointer - a title bakes a material's uniform block once with it and memcpys the block per
/// draw - so the bytes a shader ends up reading may have been written by US, on the guest's
/// behalf, with no guest store anywhere near them. "No guest store ever writes that address"
/// then reads as "it must be static data" when the real answer is "a host call put it there"
/// (memory `vitars-host-call-reference-semantics`).
pub(in crate::vita) fn report_uniform_write(
    ctx: &GuestCtx,
    buffer: u32,
    parameter: u32,
    base: u32,
    component_offset: u32,
    half: bool,
    src: &[u8],
    count: usize,
    // The guest address the values were READ FROM, which is where the next question goes: a
    // uniform whose VALUE is wrong was handed that value by whoever filled this struct, and a
    // store watch cannot be pointed at it without the address. The write DESTINATION is already
    // on the line and is a different address entirely.
    source: u32,
) {
    use std::sync::OnceLock;
    static WATCH: OnceLock<(Vec<u32>, Vec<String>)> = OnceLock::new();
    let (addrs, names) = WATCH.get_or_init(|| {
        let (mut a, mut n) = (Vec::new(), Vec::new());
        // Through the knob table, not `std::env::var`. This watch names the guest code that
        // WROTE a uniform, and the uniform this project needs it for (`screenTintColour`, the
        // white-out) is written on the BROWSER and never on the desktop - so the one engine
        // that can answer could not set the knob at all.
        for t in crate::knobs::var("VITARS_UNIFORM_WATCH")
            .unwrap_or_default()
            .split(',')
        {
            let t = t.trim();
            if t.is_empty() {
                continue;
            }
            match u32::from_str_radix(t.trim_start_matches("0x"), 16) {
                Ok(v) => a.push(v),
                Err(_) => n.push(t.to_string()),
            }
        }
        (a, n)
    });
    if (addrs.is_empty() && names.is_empty()) || count == 0 {
        return;
    }
    // The byte range this call touched, in the buffer's own addressing.
    let first = base * if half { 2 } else { 1 } + component_offset;
    let last = first + count as u32 - 1;
    let (lo, hi) = match half {
        true => (buffer + (first / 2) * 4, buffer + (last / 2) * 4 + 3),
        false => (buffer + first * 4, buffer + last * 4 + 3),
    };
    // The parameter's name, which is what makes the line readable AND is the other way to
    // select one: an offset says where the write went, the name says what the guest thought it
    // was writing.
    let name = (parameter != 0)
        .then(|| {
            let rel = ctx.read_u32(parameter);
            ctx.read_cstr(parameter.wrapping_add(rel), 64)
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "<unnamed>".into());
    if !addrs.iter().any(|&a| a >= lo && a <= hi)
        && !names.iter().any(|n| name.contains(n.as_str()))
    {
        return;
    }
    // Materialised only here, on the watch's rare hit: the handler
    // itself moves source bytes, not values.
    let values: Vec<f32> = (0..count)
        .map(|i| {
            src.get(i * 4..i * 4 + 4)
                .map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        })
        .collect();
    // At WARN on `vitars::gxm`, not `eprintln!`: a browser has no stderr the panel can show,
    // and this watch exists to be read on the engine where the write happens.
    tracing::warn!(
        target: "vitars::gxm",
        "gxm uniform watch: sceGxmSetUniformDataF wrote {name} ({}) into {lo:#x}..={hi:#x} of \
         buffer {buffer:#x} - reg {base}, component offset {component_offset}, values {values:?} \
         READ FROM {source:#x}, \
         leaving {:08x} at {lo:#x}, from lr={:#010x}",
        if half { "F16" } else { "F32" },
        ctx.read_u32(lo),
        ctx.regs[14]
    );
}

/// void sceGxmSetVertexStream(context, unsigned int streamIndex, const void *data)
///
/// A stream binding is a POINTER on hardware - unlike a texture binding, which GXM copies
/// by value - so it lives in the context block like the rest of the sticky state.
#[hostcall]
pub(in crate::vita) fn set_vertex_stream(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    stream_index: u32,
    data: u32,
) -> i32 {
    gxmctx::set_stream(ctx, context, stream_index, data);
    0
}

/// int sceGxmDraw(context, SceGxmPrimitiveType primitive, SceGxmIndexFormat
///     indexType, const void *indexData, unsigned int indexCount)  -- 5 args.
pub(in crate::vita) fn draw(ctx: &mut GuestCtx, st: &mut VitaState) {
    let primitive = ctx.arg(1);
    let index_format = ctx.arg(2);
    let index_data = ctx.arg(3);
    let index_count = ctx.arg(4);
    let draw = crate::host_calls::DeferredDraw::Indexed {
        primitive,
        index_format,
        index_data,
        index_count,
        index_wrap: 0,
    };
    if let Some(r) = defer_draw(ctx, st, draw) {
        ctx.ret(r as u32);
        return;
    }
    st.record_draw(ctx, primitive, index_format, index_data, index_count, 0);
    ctx.ret(0);
}

/// int sceGxmDrawInstanced(context, SceGxmPrimitiveType primitive, SceGxmIndexFormat
///     indexType, const void *indexData, unsigned int indexCount, unsigned int
///     indexWrap)  -- 6 args. Same draw as `sceGxmDraw` with hardware instancing: the
/// index buffer is replayed once per instance, incrementing the instance index every
/// `indexWrap` indices. The wrap travels with the draw: the deferred geometry read expands
/// every instance into the interleaved buffer (a per-instance stream contributes row `k` to
/// instance `k`'s vertices) - see `TextureSnapshots::read_instanced_draw`. MEASURED before
/// that existed on a baseball title's crowd: 466 instanced draws a frame, each rendering its
/// FIRST instance only, and the stale rows past that instance's quad tiled the whole frame.
pub(in crate::vita) fn draw_instanced(ctx: &mut GuestCtx, st: &mut VitaState) {
    let primitive = ctx.arg(1);
    let index_format = ctx.arg(2);
    let index_data = ctx.arg(3);
    let index_count = ctx.arg(4);
    let index_wrap = ctx.arg(5);
    let draw = crate::host_calls::DeferredDraw::Indexed {
        primitive,
        index_format,
        index_data,
        index_count,
        index_wrap,
    };
    if let Some(r) = defer_draw(ctx, st, draw) {
        ctx.ret(r as u32);
        return;
    }
    tracing::debug!(
        target: "vitars::gxm",
        index_count, index_wrap,
        instances = index_count.checked_div(index_wrap).unwrap_or(1),
        "drawInstanced"
    );
    st.record_draw(
        ctx,
        primitive,
        index_format,
        index_data,
        index_count,
        index_wrap,
    );
    ctx.ret(0);
}

/// `SceGxmTextureType` 3-bit selector (the top 3 bits of the full type enum), as
/// stored in control word 1 bits 29..31.
pub(in crate::vita) const TYPE_SWIZZLED: u32 = 0;
pub(in crate::vita) const TYPE_CUBE: u32 = 2; // 0x4000_0000 >> 29
pub(in crate::vita) const TYPE_LINEAR: u32 = 3; // 0x6000_0000 >> 29
pub(in crate::vita) const TYPE_TILED: u32 = 4; // 0x8000_0000 >> 29
pub(in crate::vita) const TYPE_SWIZZLED_ARBITRARY: u32 = 5; // 0xA000_0000 >> 29
pub(crate) const TYPE_LINEAR_STRIDED: u32 = 6; // 0xC000_0000 >> 29
pub(in crate::vita) const TYPE_CUBE_ARBITRARY: u32 = 7; // 0xE000_0000 >> 29

/// void sceGxmSetFragmentTexture(context, unsigned int textureIndex, const
///     SceGxmTexture *texture)
pub(in crate::vita) fn set_fragment_texture(ctx: &mut GuestCtx, st: &mut VitaState) {
    let unit = ctx.arg(1);
    let texture = ctx.arg(2);
    // NOTE the "all-zero control words at bind time" report that used to live here is GONE,
    // and deliberately so rather than by omission. It compared the words at the bind against
    // the words at the draw to tell a texture that was never initialised from one whose
    // struct was reused afterwards. Now that a binding IS a by-value copy taken at the bind,
    // the draw-time report can make that distinction from the binding alone - all-zero copied
    // words mean they were zero when they were copied - so a second, bind-time report would
    // be a worse-informed duplicate. It also could not have survived: this handler now runs
    // for a few binds a run, not 1,275 a frame, so the report would have gone quiet and read
    // as "this stopped happening".
    // The context the GUEST named, recorded before the handler discards it - see
    // `TextureSlotWrites::last_bind_context` for the divergence this exists to catch.
    st.note_bind_context(ctx.arg(0));
    st.bind_fragment_texture(ctx, unit, texture);
    ctx.ret(0);
}

/// The `sceGxmTextureInit*` family: (SceGxmTexture *texture, const void *data,
/// SceGxmTextureFormat texFormat, unsigned int width, unsigned int height,
/// unsigned int mipCount|byteStride). Writes the 16-byte control-word struct the
/// guest will later hand to sceGxmSetFragmentTexture, and records the exact format
/// so the channel swizzle survives. Layout per vitasdk `gxm.h struct SceGxmTexture`.
/// The argument checks every `sceGxmTextureInit*` makes before it writes anything. The
/// boundaries are the ones a homebrew test recorded on a real console: a NULL texture is
/// INVALID_POINTER; a width or height of 0 or above 4096 is INVALID_VALUE; data that is not
/// 4-byte aligned is INVALID_ALIGNMENT; a swizzled or cube texture whose sides are not powers
/// of two is INVALID_ALIGNMENT (255x256 fails, 4096x4096 succeeds); a mip count above 13 is
/// INVALID_VALUE; and a strided texture's stride is held to [`check_byte_stride`]. NULL data is
/// accepted - it is `sceGxmTextureValidate` that refuses it.
///
/// Not checked, because the rule is not known: the same run saw a TILED 1x1 texture refused
/// (INVALID_VALUE) and a tiled 33x32 one accepted.
pub(in crate::vita) fn check_texture_init(
    texture: u32,
    data: u32,
    type_field: u32,
    width: u32,
    height: u32,
    mip_or_stride: u32,
) -> Result<(), i32> {
    if texture == 0 {
        return Err(SCE_GXM_ERROR_INVALID_POINTER);
    }
    if !(1..=4096).contains(&width) || !(1..=4096).contains(&height) {
        return Err(SCE_GXM_ERROR_INVALID_VALUE);
    }
    if type_field == TYPE_LINEAR_STRIDED {
        check_byte_stride(mip_or_stride)?;
    } else if mip_or_stride > MAX_MIP_COUNT {
        return Err(SCE_GXM_ERROR_INVALID_VALUE);
    }
    if data & 3 != 0 {
        return Err(SCE_GXM_ERROR_INVALID_ALIGNMENT);
    }
    if pot_type(type_field) && !(width.is_power_of_two() && height.is_power_of_two()) {
        return Err(SCE_GXM_ERROR_INVALID_ALIGNMENT);
    }
    Ok(())
}

pub(in crate::vita) fn texture_init(ctx: &mut GuestCtx, st: &mut VitaState, type_field: u32) {
    let texture = ctx.arg(0);
    let data = ctx.arg(1);
    let tex_format = ctx.arg(2);
    let width = ctx.arg(3);
    let height = ctx.arg(4);

    // The 6th argument is `mipCount` for every layout except LINEAR_STRIDED, where it is the
    // explicit byte stride - packed into word 0 (see [`pack_linear_stride`]), so it travels with
    // the struct and `sceGxmTextureGetStride` reads it back out of the words.
    let mip_or_stride = ctx.arg(5);
    let strided = type_field == TYPE_LINEAR_STRIDED;
    if let Err(e) = check_texture_init(texture, data, type_field, width, height, mip_or_stride) {
        tracing::warn!(
            target: "vitars::warning",
            texture = format_args!("{texture:#x}"), data = format_args!("{data:#x}"),
            type_field, width, height, mip_or_stride, error = format_args!("{:#010x}", e as u32),
            "sceGxmTextureInit*: arguments the console rejects - refused with its error, and the texture left unwritten"
        );
        ctx.ret(e as u32);
        return;
    }

    write_texture_control_words(
        ctx,
        texture,
        type_field,
        (tex_format >> 24) & 0xff,
        (tex_format >> 12) & 0x7,
        width,
        height,
        data,
        if strided {
            Level0::Stride(mip_or_stride)
        } else {
            Level0::Mips(mip_or_stride)
        },
    );
    if strided {
        tracing::debug!(
            target: "vitars::texinit",
            texture = format_args!("{texture:#x}"), data = format_args!("{data:#x}"),
            width, height, byte_stride = mip_or_stride,
            "sceGxmTextureInitLinearStrided"
        );
    }
    st.set_texture_format(texture, tex_format);
    ctx.ret(0);
}

/// int sceGxmTextureSetData(SceGxmTexture *texture, const void *data): rewrite the
/// data-address control word (word 2), preserving its low 2 lod bits.
pub(in crate::vita) fn texture_set_data(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let texture = ctx.arg(0);
    let data = ctx.arg(1);
    let lod = ctx.read_u32(texture + 8) & 0x3;
    ctx.write_u32(texture + 8, (data & 0xffff_fffc) | lod);
    ctx.ret(0);
}

/// int sceGxmTextureSetFormat(SceGxmTexture *texture, SceGxmTextureFormat fmt)
pub(in crate::vita) fn texture_set_format(ctx: &mut GuestCtx, st: &mut VitaState) {
    let texture = ctx.arg(0);
    let fmt = ctx.arg(1);
    // THE WHOLE FORMAT, IN ALL THREE PLACES `write_texture_control_words` PUTS IT: the 5-bit
    // base in word 1, its top bit in word 0 bit 31, the swizzle in word 3. Writing only word 1
    // left a stale extension bit behind - MEASURED on a fighting title that inits its IBL cubes
    // as U2F10F10F10 (0x9a) and then sets F11F11F10 (0x1a): every COPY of the struct (resolved
    // from its words, not the recorded format) sampled the F11F11F10 cube as U2F10F10F10, and
    // the characters it lit came out cyan where they are purple.
    let base_format = (fmt >> 24) & 0xff;
    let w0 = (ctx.read_u32(texture) & !(1 << 31)) | (((base_format >> 7) & 1) << 31);
    let w1 = (ctx.read_u32(texture + 4) & !(0x1f << 24)) | ((base_format & 0x1f) << 24);
    let w3 = (ctx.read_u32(texture + 12) & !(texword3::SWIZZLE_MASK << texword3::SWIZZLE_SHIFT))
        | (((fmt >> 12) & texword3::SWIZZLE_MASK) << texword3::SWIZZLE_SHIFT);
    ctx.write_u32(texture, w0);
    ctx.write_u32(texture + 4, w1);
    ctx.write_u32(texture + 12, w3);
    st.set_texture_format(texture, fmt);
    ctx.ret(0);
}

/// void *sceGxmTextureGetData(const SceGxmTexture *texture)
pub(in crate::vita) fn texture_get_data(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let data = ctx.read_u32(texture + 8) & 0xffff_fffc;
    ctx.ret(data);
}

/// sceGxmTextureGetWidth/Height, out of control word 1 by the texture's own type - see
/// [`texture_dims`].
pub(in crate::vita) fn texture_get_dim(ctx: &mut GuestCtx, width: bool) {
    let texture = ctx.arg(0);
    let (w, h) = texture_dims(ctx.read_u32(texture + 4));
    ctx.ret(if width { w } else { h });
}

/// int sceGxmTextureSetWidth/SetHeight(SceGxmTexture *texture, unsigned int size): rewrite one
/// side in control word 1, held to the same checks init makes of it - 1..=4096, and a power of
/// two for a swizzled or cube texture, whose word stores the log2.
pub(in crate::vita) fn texture_set_dim(ctx: &mut GuestCtx, width: bool) {
    let texture = ctx.arg(0);
    let size = ctx.arg(1);
    if texture == 0 {
        ctx.ret(SCE_GXM_ERROR_INVALID_POINTER as u32);
        return;
    }
    let w1 = ctx.read_u32(texture + 4);
    let type_field = (w1 >> 29) & 0x7;
    if !(1..=4096).contains(&size) {
        ctx.ret(SCE_GXM_ERROR_INVALID_VALUE as u32);
        return;
    }
    if pot_type(type_field) && !size.is_power_of_two() {
        ctx.ret(SCE_GXM_ERROR_INVALID_ALIGNMENT as u32);
        return;
    }
    let (w, h) = texture_dims(w1);
    let (w, h) = if width { (size, h) } else { (w, size) };
    let sizes = texture_dims_field(type_field, w, h);
    let mask = texture_dims_field(type_field, 4096, 4096) | texture_dims_field(type_field, 1, 1);
    let keep = if pot_type(type_field) {
        !0x000f_000f
    } else {
        !0x00ff_ffff
    };
    debug_assert_eq!(mask & keep, 0);
    ctx.write_u32(texture + 4, (w1 & keep) | sizes);
    ctx.ret(0);
}

/// int sceGxmTextureSetStride(SceGxmTexture *texture, unsigned int byteStride): re-pack a
/// strided texture's stride. Any other type has no stride - its bits are sampler state - and
/// is refused UNSUPPORTED; the stride is held to init's own check.
pub(in crate::vita) fn texture_set_stride(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let byte_stride = ctx.arg(1);
    if texture == 0 {
        ctx.ret(SCE_GXM_ERROR_INVALID_POINTER as u32);
        return;
    }
    if (ctx.read_u32(texture + 4) >> 29) & 0x7 != TYPE_LINEAR_STRIDED {
        ctx.ret(SCE_GXM_ERROR_UNSUPPORTED as u32);
        return;
    }
    if let Err(e) = check_byte_stride(byte_stride) {
        ctx.ret(e as u32);
        return;
    }
    let w0 = ctx.read_u32(texture);
    ctx.write_u32(
        texture,
        (w0 & !STRIDE_BITS) | pack_linear_stride(byte_stride),
    );
    ctx.ret(0);
}

/// SceGxmTextureNormalizeMode sceGxmTextureGetNormalizeMode(const SceGxmTexture *texture):
/// control word 3 bit 31, answered in the enum's own position (`0x80000000` when set).
pub(in crate::vita) fn texture_get_normalize_mode(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    ctx.ret(ctx.read_u32(texture + 12) & texword3::NORMALIZE);
}

/// int sceGxmTextureSetNormalizeMode(SceGxmTexture *texture, SceGxmTextureNormalizeMode mode):
/// stores bit 31 of the mode. Cleared, the texture is addressed in texels rather than 0..1 -
/// which the renderer does not do, so that is reported once.
pub(in crate::vita) fn texture_set_normalize_mode(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let mode = ctx.arg(1) & texword3::NORMALIZE;
    if mode == 0 {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::warn!(
                target: "vitars::warning",
                texture = format_args!("{texture:#x}"),
                "sceGxmTextureSetNormalizeMode(DISABLED): a texture addressed in texels - stored, \
                 but still sampled with 0..1 coordinates, so it will sample the wrong texels"
            );
        }
    }
    let w3 = ctx.read_u32(texture + 12);
    ctx.write_u32(texture + 12, (w3 & !texword3::NORMALIZE) | mode);
    ctx.ret(0);
}

/// int sceGxmTextureValidate(const SceGxmTexture *texture): NULL is INVALID_POINTER, and a
/// texture with no data is refused with the code a console run recorded for one initialised
/// over NULL data (init itself accepts it).
pub(in crate::vita) fn texture_validate(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let r = if texture == 0 {
        SCE_GXM_ERROR_INVALID_POINTER
    } else if ctx.read_u32(texture + 8) & 0xffff_fffc == 0 {
        SCE_GXM_ERROR_INVALID_TEXTURE_DATA_POINTER
    } else {
        0
    };
    ctx.ret(r as u32);
}

/// SceGxmTextureFormat sceGxmTextureGetFormat(const SceGxmTexture *texture)
pub(in crate::vita) fn texture_get_format(ctx: &mut GuestCtx, st: &mut VitaState) {
    let texture = ctx.arg(0);
    // Prefer the exact format we recorded; otherwise reconstruct it from the control words the
    // same way `write_texture_control_words` lays it down (base + word 0's extension bit + the
    // word 3 swizzle).
    let fmt = st.texture_format(texture).unwrap_or_else(|| {
        let base = ((ctx.read_u32(texture + 4) >> 24) & 0x1f) | (ctx.read_u32(texture) >> 31) << 7;
        let swizzle =
            (ctx.read_u32(texture + 12) >> texword3::SWIZZLE_SHIFT) & texword3::SWIZZLE_MASK;
        (base << 24) | (swizzle << 12)
    });
    ctx.ret(fmt);
}

/// int sceGxmDisplayQueueAddEntry(oldBuffer, newBuffer, const void *callbackData)
///
/// This call IS the flip request: the display queue flips to the new buffer at the vsync
/// after its GPU work completes, by running the title's callback, whose
/// `sceDisplaySetFrameBuf` names the buffer (see `display::set_frame_buf`, which presents
/// too). The capture needs the flip recorded HERE as well - a frame's scenes are classified
/// against the buffers flipped while they were captured, and the callback runs a frame
/// later; without it a golf title's display image was retired under a draw still sampling
/// it (155 `gxm-display-image has been destroyed` errors and 5 of 12 shots changed).
///
/// The callback data is the TITLE'S OWN struct. The SDK sample puts the buffer address in
/// its first word; a baseball title passes a `SceDisplayFrameBuf`, whose first word is the
/// struct size `0x18` and whose second is the address. So this presents the first of the
/// data's leading words that is an address the guest has named as a display buffer or a
/// colour surface (`VitaState::flip_candidates`), and nothing when none is. NOT "a target a
/// scene rendered into": a golf title's final pass renders one buffer and flips another, and
/// rejecting its flips moved its vblank pacing and with it every animation's phase.
pub(in crate::vita) fn display_queue_add_entry(ctx: &mut GuestCtx, st: &mut VitaState) {
    // THE FRAME'S GEOMETRY IS READ HERE WHETHER OR NOT A BUFFER IS NAMED. This call ends the
    // display frame (the scheduler's boundary, and the capture's), every scene of it has ended
    // and been queued, and the GPU may read its vertices from now on - so nothing the guest may
    // legitimately write changes them. It was read only when the callback data named a known
    // buffer, and otherwise only at the callback's `sceDisplaySetFrameBuf` a frame later: a
    // presenter taking the frame in between found every scene pending and showed nothing.
    // MEASURED (a fighting title's fight, browser): ~8% of frames never shown that way.
    st.resolve_at_flip(ctx);
    let callback_data = ctx.arg(2);
    if callback_data != 0 {
        let words: Vec<u32> = (0..8)
            .map(|i| ctx.read_u32(callback_data + i * 4))
            .collect();
        let named = words
            .iter()
            .copied()
            .find(|w| *w != 0 && st.flip_candidates.contains(w));
        if let Some(buffer) = named {
            st.present(buffer);
        }
    }
    // Diagnostic (`RUST_LOG=vitars::display=trace`): WHICH BUFFER REACHES THE PANEL AT
    // EACH VSYNC is the whole question when a title's picture strobes, and it cannot be
    // read off the scene list - the renderer presents the last scene's TARGET, which is a
    // different statement from the guest's own flip. Logged with the clock and the vblank
    // grid position so a flip can be placed against the vsync it latches at.
    tracing::trace!(
        target: "vitars::display",
        thid = st.current_thread(),
        callback_data = format_args!("{callback_data:#010x}"),
        old = format_args!("{:#010x}", ctx.arg(0)),
        new = format_args!("{:#010x}", ctx.arg(1)),
        us = st.now_us(),
        vcount = super::super::display::vcount(st),
        // How many entries are waiting for the guest's display-queue callback. GXM runs that
        // callback once per entry; a depth that GROWS is this engine failing to keep up, and
        // the ring of callback-data slots is finite, so a growing depth eventually hands the
        // callback the wrong entry's data.
        cb_pending = st.display_callback_backlog(),
        "queue add entry"
    );
    // Run the registered display callback as guest code (preemptive mode): the
    // game's own buffer bookkeeping lives there, and a double-buffered title
    // spins forever after two frames if it never runs.
    st.enqueue_display_callback(ctx, callback_data);
    // Pace the caller to the scanout. On hardware this call is where a title waits for
    // the display, and without the wait the frame rate is "however fast the guest can
    // draw" - 216 fps on this title's front end against a 60 Hz panel. See
    // [`VitaState::pace_flip`]. Only in the preemptive model: a run-to-completion host
    // has no scheduler to park against and treats a flip as a plain continue.
    if st.is_preemptive() {
        st.pace_flip(FRAME_US);
    }
    ctx.ret(0);
}

/// One display period: the Vita panel is 60 Hz.
pub(in crate::vita) const FRAME_US: u64 = 1_000_000 / 60;

// Fixed-function pipeline state setters
//
// Each `sceGxmSet*` below writes ONE WORD of the sticky GXM context state, which lives in
// the guest's own context memory exactly as it does on hardware - see [`gxmctx`]. The state
// is read back and snapshotted into every draw at record time (`VitaState::record_draw`).
//
// The single-word shape is deliberate: one guest-memory store per setter, read back from
// the same block at draw time. A setter that wrote a host field would split the state
// between two homes.
//
// All return `void` on the Vita - the `-> i32` (0) here just parks a defined value in r0 the
// caller ignores. The enum arguments are stored verbatim as their raw GXM words.
