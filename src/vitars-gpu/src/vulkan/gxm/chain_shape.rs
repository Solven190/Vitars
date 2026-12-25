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

