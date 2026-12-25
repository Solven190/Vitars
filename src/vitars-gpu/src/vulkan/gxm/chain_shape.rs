//! Substituting rendered surfaces a later pass samples
//! or composes onto, and the chain judgements that
//! sequencing the passes adds.

use super::*;

/// Claimed texture bindings substitution served from an
/// earlier surface of the chain - a direct or converted
/// bind, a reconstructed overlay, or an exact depth
/// sample left to the depth conversion - and the distinct
/// claimed binding sets among them: their ratio is the
/// memo's compression, named in the chain timing line.
/// A self-window bind and a retained surface from an
/// earlier frame are not claimed here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ClaimedStats {
    pub(super) claimed_bindings: u64,
    pub(super) distinct_claimed: u64,
    /// Where substitution's time went, for the timing
    /// line's split - see [`SubstituteSplit`].
    pub(super) split: SubstituteSplit,
}

impl ClaimedStats {
    pub(super) fn add(&mut self, other: ClaimedStats) {
        self.claimed_bindings += other.claimed_bindings;
        self.distinct_claimed += other.distinct_claimed;
        self.split.add(other.split);
    }
}

/// Substitution's cost split, summed a chain: the
/// per-texel reconstruction, the scene clone a CPU
/// action forces, how many distinct CPU actions were
/// spelled and draws the clone carried, and the
/// materialisations by the site that paid each fence
/// wait. The materialisation wait itself is timed in
/// the caller's closures, where the fence is; what is
/// left of substitution after wait, reconstruction and
/// clone is the scan, named as the rest in the timing
/// line instead of inferred from the total.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SubstituteSplit {
    pub(super) recon: std::time::Duration,
    pub(super) clone: std::time::Duration,
    pub(super) cpu_distinct: u64,
    pub(super) clone_draws: u64,
    pub(super) mat_live: u64,
    pub(super) mat_retained: u64,
    pub(super) mat_window: u64,
    pub(super) mat_plane: u64,
    /// Windows an earlier surface filled on the GPU, by
    /// distinct captured allocation: the fence and clone
    /// the CPU fill paid are the mat-window count beside
    /// it, so the two together name the family whole.
    pub(super) window_fills: u64,
}

impl SubstituteSplit {
    pub(super) fn add(&mut self, other: SubstituteSplit) {
        self.recon += other.recon;
        self.clone += other.clone;
        self.cpu_distinct += other.cpu_distinct;
        self.clone_draws += other.clone_draws;
        self.mat_live += other.mat_live;
        self.mat_retained += other.mat_retained;
        self.mat_window += other.mat_window;
        self.mat_plane += other.mat_plane;
        self.window_fills += other.window_fills;
    }
}

/// One earlier pass's depth and stencil planes, as
/// substitution judges them: the guest ranges a window
/// or descriptor claim prices, the identity an exact
/// plane sample names, and where the pass sits among
/// the live colour slots, so a colour surface drawn
/// after the plane is told from the pass's own.
#[derive(Clone, Copy, Debug)]
pub(super) struct EarlierPlane {
    pub(super) ranges: [(u32, u64); 2],
    pub(super) depth_addr: u32,
    pub(super) stencil_addr: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) scale_x: u32,
    pub(super) scale_y: u32,
    pub(super) colour_addr: u32,
    /// Live colour slots from this index drew after the
    /// plane: the pass's own colour drew before its
    /// depth store, so it is not among them.
    pub(super) live_after: usize,
}

/// The planes of the drawn passes before a scene, in
/// pass order. The caller passes drawn passes only, as
/// `draw_chain` filters them; a pass naming no plane
/// contributes none.
pub(super) fn earlier_planes<'a>(
    earlier: impl IntoIterator<Item = &'a RenderScene>,
) -> Vec<EarlierPlane> {
    let mut planes = Vec::new();
    let mut colour_slots = 0usize;
    for scene in earlier {
        if scene.depth_addr != 0 || scene.stencil_addr != 0 {
            let (width, height, scale_x, scale_y, colour_addr) =
                match scene.target.as_ref() {
                    Some(target) => {
                        let (scale_x, scale_y) =
                            sample_scale_for_count(scene_samples(target));
                        (
                            target.width,
                            target.height,
                            scale_x,
                            scale_y,
                            target.data_addr,
                        )
                    }
                    None => match scene.depth_extent {
                        Some((width, height)) => (width, height, 1, 1, 0),
                        None => (0, 0, 1, 1, 0),
                    },
                };
            planes.push(EarlierPlane {
                ranges: depth_plane_ranges_or_sample(scene),
                depth_addr: scene.depth_addr,
                stencil_addr: scene.stencil_addr,
                width,
                height,
                scale_x,
                scale_y,
                colour_addr,
                live_after: colour_slots + usize::from(scene.target.is_some()),
            });
        }
        if scene.target.is_some() {
            colour_slots += 1;
        }
    }
    planes
}

/// Whether `texture` samples an earlier plane exactly,
/// with no later plane or colour surface writing over
/// its bytes: the sample the depth conversion answers,
/// judged before any colour range containing the plane.
/// The latest plane the descriptor names exactly is the
/// writer; a later plane claiming its priced range, or
/// a later colour surface whose tight rows touch it,
/// replaced what it would read.
pub(super) fn exact_depth_claim(
    texture: &GxmTexture,
    planes: &[EarlierPlane],
    live: &[LiveColour],
) -> bool {
    let Some(spec) = depth_sample_shape(texture, false) else {
        return false;
    };
    let named = |plane: &EarlierPlane| {
        let plane_addr = match spec.plane {
            DepthPlane::Depth => plane.depth_addr,
            DepthPlane::Stencil => plane.stencil_addr,
        };
        plane_addr != 0
            && texture.data_addr == plane_addr
            && texture.data_addr != plane.colour_addr
            && ((texture.width == plane.width && texture.height == plane.height)
                || (texture.width == plane.width.saturating_mul(plane.scale_x)
                    && texture.height == plane.height.saturating_mul(plane.scale_y)))
    };
    let Some(at) = planes.iter().rposition(named) else {
        return false;
    };
    let range = texture_guest_bytes(texture);
    planes[at + 1..].iter().all(|later| {
        !later
            .ranges
            .iter()
            .any(|&(addr, bytes)| ranges_overlap(texture.data_addr, range, addr, bytes))
    }) && live[planes[at].live_after.min(live.len())..]
        .iter()
        .all(|slot| !surface_tight_intersects_descriptor(texture, &slot.surface))
}

/// The store-window refusal in detail, as a dedup key
/// without addresses and the detail itself: the captured
/// and linked counts, each captured window's address,
/// length and word alignment, the linked lengths, and
/// the captured union span a mirror would cover. The
/// class is the validation a mirror would run first -
/// count, address, alignment, length, in that order - or
/// `valid-no-mirror` where every check passes and only
/// the mirror itself is missing here. Every class still
/// refuses: no mirror is faked. Listings cap at eight
/// windows; counts and the union stay whole.
pub(super) fn store_window_detail(
    captured: &[(u32, Arc<[u8]>)],
    linked: &[vitars_shader::module::MemWindow],
) -> (String, String) {
    let class = if captured.len() != linked.len() {
        "count-mismatch"
    } else if captured.iter().any(|(addr, _)| *addr == 0) {
        "addr-zero"
    } else if captured
        .iter()
        .any(|(addr, bytes)| addr % 4 != 0 || bytes.len() % 4 != 0)
    {
        "unaligned"
    } else if captured
        .iter()
        .zip(linked)
        .any(|((_, bytes), spec)| bytes.len() != spec.bytes as usize)
    {
        "length-mismatch"
    } else {
        "valid-no-mirror"
    };
    let (union, span) = if captured.is_empty() {
        ("none".to_string(), 0)
    } else {
        let lo = captured.iter().map(|(addr, _)| u64::from(*addr)).min().unwrap_or(0);
        let hi = captured
            .iter()
            .map(|(addr, bytes)| u64::from(*addr) + bytes.len() as u64)
            .max()
            .unwrap_or(0);
        (format!("{lo:#x}..{hi:#x}"), hi - lo)
    };
    let lens: Vec<String> = captured
        .iter()
        .take(8)
        .map(|(_, bytes)| bytes.len().to_string())
        .collect();
    let mods: Vec<String> = captured
        .iter()
        .take(8)
        .map(|(addr, bytes)| format!("({},{})", addr % 4, bytes.len() % 4))
        .collect();
    let linked_bytes: Vec<String> = linked
        .iter()
        .take(8)
        .map(|spec| spec.bytes.to_string())
        .collect();
    let windows: Vec<String> = captured
        .iter()
        .take(8)
        .map(|(addr, bytes)| {
            format!("{addr:#x}+{} a4 {} l4 {}", bytes.len(), addr % 4, bytes.len() % 4)
        })
        .collect();
    let key = format!(
        "store windows class {} captured {} linked {} lens [{}] mods [{}] linked_bytes [{}] span {}",
        class,
        captured.len(),
        linked.len(),
        lens.join(" "),
        mods.join(" "),
        linked_bytes.join(" "),
        span
    );
    let detail = format!(
        "store windows class {} captured {} linked {} union {} span {} windows [{}] linked_bytes [{}]",
        class,
        captured.len(),
        linked.len(),
        union,
        span,
        windows.join(" "),
        linked_bytes.join(" ")
    );
    (key, detail)
}

/// The mixed byte space the earlier scenes left, in
/// pass order: each standing colour surface (the
/// overlay's surfaces, in their order) and each drawn
/// pass's planes behind its own colour, the depth store
/// being the later write within a pass. A plane writer
/// is injectable only where the chain retained it - its
/// store acts, or a later sample or mixed reader
/// retained it - and its guest form is known; otherwise
/// it stands by its spans and a byte it wrote last
/// refuses.
pub(super) fn byte_writers(
    earlier: &[RenderScene],
    live: &[bool],
    drew: &[bool],
    retain: &[bool],
) -> (Vec<TargetSurface>, Vec<ByteWriter>) {
    let mut surfaces: Vec<TargetSurface> = Vec::new();
    let mut writers: Vec<ByteWriter> = Vec::new();
    for (at, scene) in earlier.iter().enumerate() {
        if !drew.get(at).copied().unwrap_or(false) {
            continue;
        }
        if live.get(at).copied().unwrap_or(false)
            && let Some(target) = scene.target.as_ref()
        {
            writers.push(ByteWriter::Colour(surfaces.len()));
            surfaces.push(TargetSurface::from(target));
        }
        let ranges = depth_plane_ranges_or_sample(scene);
        if ranges.iter().any(|&(addr, bytes)| addr != 0 && bytes > 0) {
            let writer = (depth_store_acts(scene)
                || retain.get(at).copied().unwrap_or(false))
            .then(|| plane_writer(scene))
            .flatten();
            writers.push(ByteWriter::Plane { ranges, writer });
        }
    }
    (surfaces, writers)
}

/// A surface's guest byte extent, saturating: guest
/// dimensions are not yet extent-checked here.
pub(super) fn surface_bytes(stride_px: u32, width: u32, height: u32, format: u32) -> u64 {
    let bpp = crate::gpu_state::gxm_color_bytes_per_pixel(format).unwrap_or(4) as u64;
    (stride_px.max(width) as u64)
        .saturating_mul(height as u64)
        .saturating_mul(bpp)
}

pub(super) fn ranges_overlap(a_addr: u32, a_bytes: u64, b_addr: u32, b_bytes: u64) -> bool {
    if a_addr == 0 || b_addr == 0 {
        return false;
    }
    let (a, b) = (a_addr as u64, b_addr as u64);
    a < b.saturating_add(b_bytes) && b < a.saturating_add(a_bytes)
}

/// One materialisation's shape in the log, once per
/// distinct shape: the site that paid the fence wait,
/// the descriptor whole, its offset from the surface it
/// names, the conversion support the device offered, and
/// every surface its tight rows touch. A chain still
/// paying materialisations names exactly which spelling
/// no GPU path took, instead of a count alone.
pub(super) fn note_materialisation(
    site: &str,
    texture: &GxmTexture,
    base_addr: u32,
    touching: &[TargetSurface],
    support: ConvertSupport,
) {
    let offset = i64::from(texture.data_addr) - i64::from(base_addr);
    let key_surfaces: Vec<String> = touching
        .iter()
        .map(|surface| {
            format!(
                "[{} kind {:?}]",
                surface_shape_key(surface),
                surface_kind(surface)
            )
        })
        .collect();
    note_once_keyed(
        format!(
            "materialisation {site} offset {} tex [{}] selector {} mip_filter {} support shader {} byte {} lane {} word-snorm {} word-float {} float32 {} decode {} encode {} raw-encode {} raw-seed {} surfaces [{}]",
            offset,
            texture_shape_key(texture),
            selector(texture),
            texture.mip_filter,
            support.shader,
            support.byte,
            support.byte_lane,
            support.byte_word_snorm,
            support.byte_word_float,
            support.byte_float32,
            support.byte_decode,
            support.byte_encode,
            support.byte_encode_raw,
            support.raw_seed,
            key_surfaces.join(" ")
        ),
        || {
            let surfaces: Vec<String> = touching
                .iter()
                .map(|surface| {
                    format!(
                        "[{:#x} {}x{} stride {} format {:#x} gamma {} kind {:?}]",
                        surface.addr,
                        surface.width,
                        surface.height,
                        surface.stride_px,
                        surface.format,
                        surface.gamma,
                        surface_kind(surface)
                    )
                })
                .collect();
            format!(
                "materialisation {site} tex {:#x} offset {} {}x{} row {} format {:#x} selector {} texel {:?} faces {} levels {} mip_filter {} gamma {} unwritten {} support shader {} byte {} lane {} word-snorm {} word-float {} float32 {} decode {} encode {} raw-encode {} raw-seed {} surfaces [{}]",
                texture.data_addr,
                offset,
                texture.width,
                texture.height,
                texture.row_bytes,
                texture.base_format,
                selector(texture),
                texture.texel,
                texture.faces,
                texture.levels,
                texture.mip_filter,
                texture.gamma,
                texture.guest_bytes_unwritten,
                support.shader,
                support.byte,
                support.byte_lane,
                support.byte_word_snorm,
                support.byte_word_float,
                support.byte_float32,
                support.byte_decode,
                support.byte_encode,
                support.byte_encode_raw,
                support.raw_seed,
                surfaces.join(" ")
            )
        },
    );
}


/// Effective sampler LOD clamp: Vulkan requires `minLod <= maxLod`, so
/// a guest `lod_min` past the chain's last level clamps to it.
pub(super) fn effective_lod_min(lod_min: u32, levels: u32) -> u32 {
    lod_min.min(15).min(levels.saturating_sub(1))
}

/// The Vulkan viewport rectangle for one draw, or `None` only
/// past every device's viewport bounds. The shapes spell as
/// the shared fallback helper spells them: disabled, all-zero,
/// non-finite and zero-scale viewports cover the whole target,
/// and a negative xScale takes its magnitude, as the yScale
/// already does here. Refusing those shapes instead only
/// loses the frame to that same picture on the fallback.
pub(super) fn planned_viewport(
    gxp: &GxpRecompile,
    width: u32,
    height: u32,
) -> Option<(f32, f32, f32, f32)> {
    if gxp.viewport_enable == SCE_GXM_VIEWPORT_DISABLED
        || gxp.viewport.iter().all(|value| *value == 0.0)
        || !gxp.viewport.iter().all(|value| value.is_finite())
        || gxp.viewport[1] == 0.0
        || gxp.viewport[3] == 0.0
    {
        return Some((0.0, 0.0, width as f32, height as f32));
    }
    // A Vulkan viewport may extend past the framebuffer; the
    // scissor clips it, so the guest rectangle is exact here
    // where the wgpu helper must clamp it into the target.
    // Only a rectangle past every device's viewport bounds
    // (16384 at the Vulkan floor) refuses.
    let (x, y) = (
        gxp.viewport[0] - gxp.viewport[1].abs(),
        gxp.viewport[2] - gxp.viewport[3].abs(),
    );
    let (w, h) = (2.0 * gxp.viewport[1].abs(), 2.0 * gxp.viewport[3].abs());
    (x >= -16384.0 && y >= -16384.0 && w <= 16384.0 && h <= 16384.0).then_some((x, y, w, h))
}

/// Reserve `len` zeroed bytes in an arena at `align`,
/// returning the offset: uniform blocks written in place
/// instead of through a temporary vector a draw. The
/// zeroing is load-bearing where the writer leaves gaps
/// or a tail unwritten - a window block's header lanes, an
/// SA bank shorter than its block, the zero vertex after
/// repacked geometry - so those reservations keep it.
pub(super) fn arena_reserve(arena: &mut Vec<u8>, len: usize, align: usize) -> PlanResult<u64> {
    let offset = arena.len().next_multiple_of(align.max(1));
    let end = offset
        .checked_add(len)
        .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
    if end > 512 * 1024 * 1024 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    arena.resize(end, 0);
    Ok(offset as u64)
}

/// Reserve `len` bytes in an arena at `align`, filled by
/// `fill` in place, returning the offset: a writer that
/// overwrites every reserved byte - the RG32F half
/// conversion over a whole face - pays no zero-fill pass
/// over bytes it is about to replace. The alignment
/// padding before the reservation is still zeroed, and
/// the length extends only once `fill` returns, so a
/// panicking fill leaves the arena at the padding.
///
/// # Safety
///
/// `fill` must write every byte of the slice it is given
/// and read none of it: the slice is spare capacity whose
/// bytes are uninitialised until `fill` writes them, and
/// the arena's length then covers them whole.
pub(super) unsafe fn arena_reserve_filled(
    arena: &mut Vec<u8>,
    len: usize,
    align: usize,
    fill: impl FnOnce(&mut [u8]),
) -> PlanResult<u64> {
    let offset = arena.len().next_multiple_of(align.max(1));
    let end = offset
        .checked_add(len)
        .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
    if end > 512 * 1024 * 1024 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    arena.resize(offset, 0);
    arena.reserve(len);
    let spare = &mut arena.spare_capacity_mut()[..len];
    // SAFETY: `fill` writes every byte and reads none, by
    // the contract above; `MaybeUninit<u8>` and `u8` share
    // a layout, so the spare capacity is the slice it
    // fills. The length extends after, over written bytes.
    fill(unsafe { &mut *(spare as *mut [std::mem::MaybeUninit<u8>] as *mut [u8]) });
    // SAFETY: `fill` returned, so the `len` spare bytes
    // past `offset` are initialised, and the reservation
    // above sized the capacity for `end` whole.
    unsafe { arena.set_len(end) };
    Ok(offset as u64)
}
