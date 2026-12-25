//! Substituting rendered surfaces a later pass samples
//! or composes onto, and the chain judgements that
//! sequencing the passes adds.

use super::*;

/// A draw's own index count: the GXP count when a shader pair is
/// present (the fixed-function count stays zero for shader draws in
/// the live builder), the fixed-function count otherwise.
pub(super) fn effective_index_count(draw: &GxmDraw) -> u32 {
    draw.gxp
        .as_ref()
        .map_or(draw.index_count, |gxp| gxp.index_count)
}

/// A draw's index count in whole primitives: a trailing
/// partial primitive assembles nothing on hardware, so
/// the count truncates to the primitive's multiple, and
/// a draw truncating to zero rasterises, samples and
/// stores nothing. `None` where the primitive encoding
/// is unknown or no shader pair names one: assembly
/// there is not this judgement's to guess.
pub(super) fn whole_index_count(draw: &GxmDraw) -> Option<u32> {
    let gxp = draw.gxp.as_ref()?;
    let multiple = match gxp.primitive {
        0x0400_0000 | 0x1400_0000 => 2,
        0x0800_0000 => 1,
        0x0000_0000 | 0x0C00_0000 | 0x1000_0000 => 3,
        _ => return None,
    };
    Some(gxp.index_count - gxp.index_count % multiple)
}

/// Whether `draw` assembles anything: indices naming at
/// least one whole primitive. An unknown primitive or a
/// draw with no shader pair stays effective where it
/// names indices at all - assembly there is not this
/// judgement's to guess, and planning refuses it by
/// name. A partial-only draw is not effective: it
/// rasterises, samples and stores nothing.
pub(super) fn draw_is_effective(draw: &GxmDraw) -> bool {
    effective_index_count(draw) != 0 && whole_index_count(draw) != Some(0)
}

/// Whether `draw` rasterises into a `width` x `height`
/// target: a whole primitive to assemble and a region
/// clip with area there. A draw that does not samples,
/// reads and stores nothing, so no judgement may refuse
/// a chain for its bindings or windows; an unknown
/// primitive or a draw with no shader pair stays
/// effective, as [`draw_is_effective`] spells it.
pub(super) fn draw_rasterises_in(draw: &GxmDraw, width: u32, height: u32) -> bool {
    draw_is_effective(draw)
        && !draw
            .region_clip
            .rect_in(width, height)
            .is_some_and(|(_, _, w, h)| w == 0 || h == 0)
}

/// The extent `scene` rasterises at: its colour
/// target's, else a depth-only pass's stated depth
/// extent. `None` where neither states one.
pub(super) fn raster_extent(scene: &RenderScene) -> Option<(u32, u32)> {
    match scene.target.as_ref() {
        Some(target) => Some((target.width, target.height)),
        None => depth_only_extent(scene),
    }
}

/// Whether `draw` rasterises in `scene`, at the extent
/// the scene states. An extentless unnamed scene states
/// no clip area to judge, so only a partial primitive
/// or a clip-all draw rasterises nothing there.
pub(super) fn draw_rasterises(scene: &RenderScene, draw: &GxmDraw) -> bool {
    match raster_extent(scene) {
        Some((width, height)) => draw_rasterises_in(draw, width, height),
        None => {
            draw_is_effective(draw)
                && draw.region_clip.mode & 0xC000_0000
                    != vitars_platform::gpu::RegionClip::ALL
        }
    }
}

/// Whether any draw in `scene` rasterises into a `width` x `height`
/// target: a scene with none is exactly its clear, which this
/// renderer never presents or writes back as a drawn target.
pub(super) fn scene_draws_anything(scene: &RenderScene, width: u32, height: u32) -> bool {
    scene
        .draws
        .iter()
        .any(|draw| draw_rasterises_in(draw, width, height))
}

/// What one pass contributes to a chain. A pass with no
/// draws produces no pass at all, as on the wgpu chain:
/// neither colour nor depth is loaded, cleared or stored,
/// so skipping it is exact whatever surface it names,
/// unless it names no colour target, states a depth
/// extent and a later pass samples its depth exactly:
/// the wgpu chain encodes that pass and clears the
/// depth, so it draws its clear and retains it here,
/// its FORCE_LOAD and FORCE_STORE bits acting on
/// neither chain. Sampled with no extent stated, it
/// refuses by class rather than guessing one. A
/// pass whose draws all skip (no whole primitive, or a region clip
/// with no area) likewise paints and samples nothing, and
/// skipping it is exact while no depth store or later
/// depth sample would have read the attachment it cleared
/// or loaded; where a later pass reads its colour
/// surface, its clear is the picture that read sees, so
/// the pass draws its clear instead of skipping, and a
/// depth-only pass at a stated extent draws its clear
/// where its store acts or a later pass samples it,
/// loading and storing as named. A pass that draws into no named surface -
/// no target, or address zero - paints a surface nothing
/// can sample, compose onto or write back, so skipping it
/// is exact while it stores no depth, writes no guest
/// memory through a store window, and no later pass
/// samples its depth. An effective pass with no target
/// but a named depth surface at a stated extent draws
/// depth-only instead where its depth is read back - a
/// store, or a later exact sample: a render pass whose
/// sole attachment is the depth-stencil surface, loading
/// and storing it as named, so that read sees what it
/// wrote. Where nothing reads its depth the pass is
/// dead and skips exact, as an unnamed pass always did.
/// Every other shape refuses by class rather than
/// skipping a side effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChainPass {
    Draw,
    Skip,
    Refuse(&'static str),
}

/// Whether `scene`'s depth-stencil FORCE_STORE would act:
/// the store a skipped pass must not lose. A load alone
/// writes nothing and does not block a skip; a later
/// sample of the attachment is the caller's chain-level
/// judgement (`retain_depth` in [`chain_pass`]).
fn depth_store_acts(scene: &RenderScene) -> bool {
    !scene.draws.is_empty()
        && scene.depth_addr != 0
        && scene.zls_control & 0x4 != 0
        && crate::gpu_state::zls_on()
}

/// Whether any draw in `scene` would rasterise, at the
/// extent the scene states: a whole primitive to
/// assemble and a region clip with area there, or any
/// clip but clip-all where it states none.
pub(super) fn scene_has_effective_draw(scene: &RenderScene) -> bool {
    scene.draws.iter().any(|draw| draw_rasterises(scene, draw))
}

/// The depth extent a depth-only pass rasterises at,
/// where the shape spells one exactly: no colour target,
/// a named depth surface, and a stated extent inside the
/// surface cap. The capture carries no multisample count
/// for a target-less pass, so it rasterises at one
/// sample, as the wgpu depth-only encoding does.
pub(super) fn depth_only_extent(scene: &RenderScene) -> Option<(u32, u32)> {
    if scene.target.is_some() || scene.depth_addr == 0 {
        return None;
    }
    let (width, height) = scene.depth_extent?;
    (width != 0
        && height != 0
        && width <= vitars_platform::gpu::MAX_SURFACE_EXTENT
        && height <= vitars_platform::gpu::MAX_SURFACE_EXTENT)
        .then_some((width, height))
}

/// [`ChainPass`] for one scene, given whether a later pass
/// samples its depth or stencil plane exactly and whether
/// a later pass reads its colour surface.
pub(super) fn chain_pass(scene: &RenderScene, retain_depth: bool, colour_read: bool) -> ChainPass {
    if scene.draws.is_empty() {
        if retain_depth
            && scene.target.is_none()
            && (scene.depth_addr != 0 || scene.stencil_addr != 0)
        {
            return if depth_only_extent(scene).is_some() {
                ChainPass::Draw
            } else {
                ChainPass::Refuse("empty-depth-sampled-extentless")
            };
        }
        return ChainPass::Skip;
    }
    let draws_anything = scene_has_effective_draw(scene);
    if !draws_anything {
        if depth_only_extent(scene).is_some() && (depth_store_acts(scene) || retain_depth) {
            return ChainPass::Draw;
        }
        if depth_store_acts(scene) {
            return ChainPass::Refuse("no-effective-draw-depth-store");
        }
        if retain_depth {
            return ChainPass::Refuse("no-effective-draw-depth-sampled");
        }
        if colour_read
            && scene
                .target
                .as_ref()
                .is_some_and(|target| target.data_addr != 0)
        {
            return ChainPass::Draw;
        }
        return ChainPass::Skip;
    }
    match scene.target.as_ref() {
        Some(target) if target.data_addr != 0 => ChainPass::Draw,
        _ => {
            let store_window = scene.draws.iter().any(|draw| {
                // The linked spec beside the captured
                // windows: a capture that missed the
                // window does not make the guest write
                // skippable.
                draw_rasterises(scene, draw)
                    && draw.gxp.as_ref().is_some_and(|gxp| {
                        !gxp.frag_store_windows.is_empty()
                            || !vitars_shader::store_windows_for_fragment_blob(&gxp.fprog)
                                .is_empty()
                    })
            });
            if store_window {
                ChainPass::Refuse("unnamed-effective-draw-store-window")
            } else if depth_only_extent(scene).is_some() {
                // Depth-only: the store and the later
                // sample are served by drawing it, at
                // the extent its depth surface states.
                // Neither standing, nothing reads its
                // depth and the skip is exact.
                if depth_store_acts(scene) || retain_depth {
                    ChainPass::Draw
                } else {
                    ChainPass::Skip
                }
            } else if depth_store_acts(scene) {
                ChainPass::Refuse("unnamed-effective-draw-depth-store")
            } else if retain_depth {
                ChainPass::Refuse("unnamed-effective-draw-depth-sampled")
            } else {
                ChainPass::Skip
            }
        }
    }
}

/// Which passes a later effective draw reads the colour
/// surface of, by fragment or vertex texture binding or
/// memory window overlapping the target's guest range,
/// or by composing onto a target overlapping it, whose
/// load or seed reads the surface whole. Only a pass
/// whose draws all skip needs the verdict: it draws its
/// clear where the read stands, and skips exact where
/// nothing reads the surface it would have cleared.
pub(super) fn colour_read_flags(scenes: &[RenderScene]) -> Vec<bool> {
    scenes
        .iter()
        .enumerate()
        .map(|(index, scene)| {
            let Some(target) = scene.target.as_ref().filter(|t| t.data_addr != 0) else {
                return false;
            };
            if scene.draws.is_empty() || scene_has_effective_draw(scene) {
                return false;
            }
            let bytes = target_bytes(target);
            scenes[index + 1..].iter().any(|later| {
                // Composition: a later pass drawing into a
                // target overlapping this surface loads or
                // seeds from what stands there, so the
                // clear is part of its picture.
                let composes = later.target.as_ref().is_some_and(|later_target| {
                    later_target.data_addr != 0
                        && ranges_overlap(
                            later_target.data_addr,
                            target_bytes(later_target),
                            target.data_addr,
                            bytes,
                        )
                }) && scene_has_effective_draw(later);
                composes
                    || later
                        .draws
                        .iter()
                        .filter(|draw| draw_rasterises(later, draw))
                        .any(|draw| {
                            let Some(gxp) = draw.gxp.as_ref() else {
                                return false;
                            };
                            gxp.textures
                                .iter()
                                .chain(gxp.vertex_textures.iter())
                                .any(|bound| {
                                    let tex = &bound.tex;
                                    ranges_overlap(
                                        tex.data_addr,
                                        (tex.row_bytes.max(tex.width.saturating_mul(4)) as u64)
                                            .saturating_mul(tex.height as u64),
                                        target.data_addr,
                                        bytes,
                                    )
                                })
                                || gxp
                                    .mem_windows
                                    .iter()
                                    .chain(gxp.frag_mem_windows.iter())
                                    .any(|window| {
                                        window_overlaps(window, target.data_addr, bytes)
                                    })
                        })
            })
        })
        .collect()
}

/// The earlier surfaces an overlay judgement weighed, in
/// pass order with their standing, for a refusal log: the
/// latest claiming target alone no longer says why a
/// descriptor the overlay cannot cover refused.
pub(super) fn overlay_summary(scenes: &[RenderScene], live: &[bool]) -> String {
    let surfaces: Vec<String> = scenes
        .iter()
        .zip(live)
        .filter_map(|(scene, live)| {
            scene.target.as_ref().map(|target| {
                format!(
                    "[{:#x} {}x{} stride {} format {:#x} gamma {} live {}]",
                    target.data_addr,
                    target.width,
                    target.height,
                    target.stride_px,
                    target.format,
                    target.gamma,
                    live
                )
            })
        })
        .collect();
    format!("[{}]", surfaces.join(" "))
}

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

/// One target's shape for a refusal detail: every field
/// a seeding or sampling judgement reads, spelled once.
fn target_shape(target: &RttTarget) -> String {
    format!(
        "{:#x} {}x{} stride {} format {:#x} gamma {} msaa {}/{} kind {:?} guest_bpp {:?}",
        target.data_addr,
        target.width,
        target.height,
        target.stride_px,
        target.format,
        target.gamma,
        target.multisample,
        target.msaa_downscale,
        ColourKind::of(target),
        crate::gpu_state::gxm_color_bytes_per_pixel(target.format)
    )
}

/// A target's shape without its address: the dedup key
/// a refusal detail carrying addresses keys on, so a
/// new allocation spelling one refusal cannot spend
/// the log cap again.
fn target_shape_key(target: &RttTarget) -> String {
    format!(
        "{}x{} stride {} format {:#x} gamma {} msaa {}/{} kind {:?} guest_bpp {:?}",
        target.width,
        target.height,
        target.stride_px,
        target.format,
        target.gamma,
        target.multisample,
        target.msaa_downscale,
        ColourKind::of(target),
        crate::gpu_state::gxm_color_bytes_per_pixel(target.format)
    )
}

/// A surface's shape without its address, for a dedup key.
pub(super) fn surface_shape_key(surface: &TargetSurface) -> String {
    format!(
        "{}x{} stride {} format {:#x} gamma {}",
        surface.width, surface.height, surface.stride_px, surface.format, surface.gamma
    )
}

/// The overlay's shapes without addresses, for a dedup key.
fn overlay_key(scenes: &[RenderScene], live: &[bool]) -> String {
    let surfaces: Vec<String> = scenes
        .iter()
        .zip(live)
        .filter_map(|(scene, live)| {
            scene
                .target
                .as_ref()
                .map(|target| format!("[{} live {}]", target_shape_key(target), live))
        })
        .collect();
    format!("[{}]", surfaces.join(" "))
}

/// A descriptor's shape without its address, for a dedup key.
pub(super) fn texture_shape_key(texture: &GxmTexture) -> String {
    format!(
        "{}x{} faces {} levels {} format {:#x} swizzle {:#x} row {} gamma {} unwritten {} texel {:?}",
        texture.width,
        texture.height,
        texture.faces,
        texture.levels,
        texture.base_format,
        texture.swizzle,
        texture.row_bytes,
        texture.gamma,
        texture.guest_bytes_unwritten,
        texture.texel
    )
}

/// A surface whole, address included, for a refusal
/// detail: the claimer a folded refusal used to leave
/// unnamed, so the log says which surface claimed the
/// descriptor and at what delta.
pub(super) fn surface_detail(surface: &TargetSurface) -> String {
    format!(
        "[{:#x} {}x{} stride {} format {:#x} gamma {}]",
        surface.addr, surface.width, surface.height, surface.stride_px, surface.format,
        surface.gamma
    )
}

/// The plane writers a descriptor's tight rows cross, in
/// detail: each range whole with its delta from the
/// descriptor, and the writer behind it where one is
/// retained - depth and stencil addresses, extent,
/// stride, guest format and layout - or that none is,
/// which is itself the refusal's cause. Formatted only
/// where a refusal's dedup key is new.
pub(super) fn mixed_plane_detail(texture: &GxmTexture, range: u64, writers: &[ByteWriter]) -> String {
    let mut named: Vec<String> = Vec::new();
    let mut total = 0usize;
    for writer in writers {
        let ByteWriter::Plane {
            ranges,
            writer: plane,
        } = writer
        else {
            continue;
        };
        for &(addr, bytes) in ranges {
            if !ranges_overlap(texture.data_addr, range, addr, bytes)
                || !descriptor_tight_intersects_range(texture, addr, bytes)
            {
                continue;
            }
            total += 1;
            if named.len() < 4 {
                let writer = match plane {
                    Some(plane) => format!(
                        "writer depth {:#x} stencil {:#x} {}x{} stride {} format {:#x} layout {:?}",
                        plane.depth_addr,
                        plane.stencil_addr,
                        plane.width,
                        plane.height,
                        plane.stride_samples,
                        plane.guest_format,
                        plane.layout
                    ),
                    None => "writer none".to_string(),
                };
                named.push(format!(
                    "[range {:#x}+{} delta {} {}]",
                    addr,
                    bytes,
                    i64::from(texture.data_addr) - i64::from(addr),
                    writer
                ));
            }
        }
    }
    format!("planes {total} [{}]", named.join(" "))
}

/// Name a mixed depth overlap refusal whole: the
/// descriptor, and every plane range its tight rows
/// cross. The dedup key carries the first crossing
/// range's size and whether a writer is retained, so
/// an injectable crossing and an unretained one log
/// apart; addresses ride the detail alone.
pub(super) fn note_mixed_depth_overlap(texture: &GxmTexture, range: u64, writers: &[ByteWriter]) {
    let first = writers.iter().find_map(|writer| match writer {
        ByteWriter::Plane {
            ranges,
            writer: plane,
        } => ranges
            .iter()
            .find(|&&(addr, bytes)| {
                ranges_overlap(texture.data_addr, range, addr, bytes)
                    && descriptor_tight_intersects_range(texture, addr, bytes)
            })
            .map(|&(_, bytes)| (bytes, plane.is_some())),
        ByteWriter::Colour(_) => None,
    });
    let (plane_bytes, injectable) = first.unwrap_or((0, false));
    note_texture_refusal_keyed(
        format!(
            "mixed depth overlap tex [{}] plane-bytes {} injectable {}",
            texture_shape_key(texture),
            plane_bytes,
            injectable
        ),
        || {
            format!(
                "mixed depth overlap tex {:#x} {}x{} format {:#x} row {} unwritten {} writers {} {}",
                texture.data_addr,
                texture.width,
                texture.height,
                texture.base_format,
                texture.row_bytes,
                texture.guest_bytes_unwritten,
                writers.len(),
                mixed_plane_detail(texture, range, writers)
            )
        },
    );
}

/// A pass the chain cannot skip exactly, in detail, once
/// per distinct shape: its class, draw and effective-draw
/// counts, the depth hand-off it names, and its target
/// whole, so one log says which side effect skipping
/// would have lost.
pub(super) fn note_pass_refusal(
    scenes: &[RenderScene],
    index: usize,
    live: &[bool],
    class: &str,
) {
    let scene = &scenes[index];
    let effective = scene
        .draws
        .iter()
        .filter(|draw| draw_is_effective(draw))
        .count();
    let target_key = scene
        .target
        .as_ref()
        .map_or_else(|| "none".to_string(), target_shape_key);
    note_refusal_keyed(
        IneligibleReason::ChainShape,
        format!(
            "chain pass class {} draws {} effective {} depth_named {} stencil_named {} zls {:#x} target [{}] overlay {}",
            class,
            scene.draws.len(),
            effective,
            scene.depth_addr != 0,
            scene.stencil_addr != 0,
            scene.zls_control,
            target_key,
            overlay_key(&scenes[..index], live)
        ),
        || {
            let target = scene
                .target
                .as_ref()
                .map_or_else(|| "none".to_string(), target_shape);
            format!(
                "chain pass scene {}/{} class {} draws {} effective {} depth {:#x} load {:#x} stencil {:#x} zls {:#x} target [{}] overlay {}",
                index,
                scenes.len(),
                class,
                scene.draws.len(),
                effective,
                scene.depth_addr,
                scene.depth_load_addr,
                scene.stencil_addr,
                scene.zls_control,
                target,
                overlay_summary(&scenes[..index], live)
            )
        },
    );
}

/// Whether `surface` is the exact surface `target`
/// names again: the composition the GPU image seeds
/// whole, with no overlay reinterpretation.
fn exact_identity(surface: TargetSurface, target: &RttTarget) -> bool {
    let (width, height) = stored_extent(target);
    surface.addr == target.data_addr
        && surface.width == width
        && surface.height == height
        && surface.stride_px == target.stride_px
        && surface.format == target.format
        && surface.gamma == target.gamma
}

/// What a pass's start owes the earlier surfaces:
/// nothing, where no surface wrote into its tight rows
/// past the exact image; a seed where one did, the
/// same-extent reformat alone exempt from refusing
/// where no seed spells exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SeedNeed {
    None,
    Exempt,
    Required,
}

/// The descriptor spelling `target`'s tight rows alone,
/// at its guest pitch and texel width, whatever its
/// format mapping: the rows a writer must touch to
/// change what the pass loads.
fn target_tight_descriptor(target: &RttTarget) -> GxmTexture {
    let bpp = crate::gpu_state::gxm_color_bytes_per_pixel(target.format).unwrap_or(4);
    let (width, height) = stored_extent(target);
    GxmTexture {
        key: 0,
        data_addr: target.data_addr,
        width,
        height,
        faces: 1,
        rgba: Texels::ready(Vec::new()),
        texel: if bpp == 8 {
            TexelSeam::Rgba16Float
        } else {
            TexelSeam::Rgba8
        },
        base_format: match bpp {
            1 => 0x00,
            2 => 0x02,
            3 => 0x98,
            8 => 0x1b,
            _ => 0x0c,
        },
        swizzle: 0,
        guest_bytes_unwritten: false,
        row_bytes: target.stride_px.max(width).saturating_mul(bpp),
        min_filter_linear: false,
        mag_filter_linear: false,
        addr_mode_u: 2,
        addr_mode_v: 2,
        lod_min: 0,
        gamma: target.gamma,
        levels: 1,
        mip_filter: 0,
        compressed: None,
        raw: None,
        planar_yuv: None,
        guest_mips: None,
    }
}

/// The seed judgement the chain start reads, over the
/// earlier surfaces that drew, in pass
/// order with their standing. Only a tight-row write
/// counts: a neighbour overlapping in pitch padding
/// alone wrote nothing the target reads, so the exact
/// or retained start stands and no seed supersedes it.
/// A writer the latest exact surface already composed
/// over is held by that image; a writer after it, or a
/// superseded surface whose bytes a store replaced
/// with no exact image after it, is not. The
/// same-extent reformat is exempt: it clears or loads
/// its own retained image, never composing onto the
/// earlier kind's bytes and never seeds. Every other
/// tight writer requires the seed.
fn seed_need(target: &RttTarget, earlier: &[(TargetSurface, bool)]) -> SeedNeed {
    let tight = target_tight_descriptor(target);
    let latest_exact = earlier
        .iter()
        .rposition(|(surface, standing)| *standing && exact_identity(*surface, target));
    let mut need = SeedNeed::None;
    for at in 0..earlier.len() {
        match seed_writer(target, earlier, at, &tight, latest_exact) {
            Some(true) => {
                if need == SeedNeed::None {
                    need = SeedNeed::Exempt;
                }
            }
            Some(false) => return SeedNeed::Required,
            None => {}
        }
    }
    need
}

/// Whether the earlier surface at `at` wrote into the
/// target's tight rows on the seed judgement's terms -
/// `Some(reformat)` where it did, the same-extent
/// reformat marked - or `None` where the exact image
/// already holds it or its rows never touch. Shared by
/// the judgement and the detail that names its
/// claimers, so the log cannot name a writer the
/// judgement did not read.
fn seed_writer(
    target: &RttTarget,
    earlier: &[(TargetSurface, bool)],
    at: usize,
    tight: &GxmTexture,
    latest_exact: Option<usize>,
) -> Option<bool> {
    let (surface, standing) = &earlier[at];
    if *standing && exact_identity(*surface, target) {
        return None;
    }
    if latest_exact.is_some_and(|exact| at < exact) {
        return None;
    }
    // Tight rows sit inside priced ranges, so a
    // priced miss is a tight miss without walking
    // rows: the steady pass pays the cheap test.
    if !ranges_overlap(
        target.data_addr,
        target_bytes(target),
        surface.addr,
        surface_bytes(
            surface.stride_px,
            surface.width,
            surface.height,
            surface.format,
        ),
    ) {
        return None;
    }
    if !surface_tight_intersects_descriptor(tight, surface) {
        return None;
    }
    let (stored_width, stored_height) = stored_extent(target);
    Some(
        surface.addr == target.data_addr
            && surface.width == stored_width
            && surface.height == stored_height
            && surface.stride_px == target.stride_px,
    )
}

/// The earlier surfaces that wrote into the target's
/// tight rows, in detail: each whole with its standing,
/// its delta from the target, and whether it is the
/// exempt reformat - the claimers a seed refusal used
/// to leave unnamed beside the later target alone.
/// Formatted only where a log line is actually taken.
pub(super) fn seed_claimer_detail(
    target: &RttTarget,
    earlier: &[(TargetSurface, bool)],
) -> String {
    let tight = target_tight_descriptor(target);
    let latest_exact = earlier
        .iter()
        .rposition(|(surface, standing)| *standing && exact_identity(*surface, target));
    let mut named: Vec<String> = Vec::new();
    let mut total = 0usize;
    for at in 0..earlier.len() {
        let Some(reformat) = seed_writer(target, earlier, at, &tight, latest_exact) else {
            continue;
        };
        total += 1;
        if named.len() < 4 {
            let (surface, standing) = &earlier[at];
            named.push(format!(
                "[{} standing {} delta {} reformat {}]",
                surface_detail(surface),
                standing,
                i64::from(target.data_addr) - i64::from(surface.addr),
                reformat
            ));
        }
    }
    format!("claimers {total} [{}]", named.join(" "))
}

/// The standing overlay a seed would compose from, in
/// detail, for the same log lines.
pub(super) fn standing_detail(earlier: &[(TargetSurface, bool)]) -> String {
    let standing: Vec<String> = earlier
        .iter()
        .filter(|(_, standing)| *standing)
        .take(4)
        .map(|(surface, _)| surface_detail(surface))
        .collect();
    format!(
        "standing {} [{}]",
        earlier.iter().filter(|(_, standing)| *standing).count(),
        standing.join(" ")
    )
}

/// What the overlap seed concluded: no seed owed, the
/// seed's bytes, or a required seed no spelling serves,
/// which refuses the chain rather than rendering the
/// stale exact, retained or cleared start.
#[derive(Debug)]
pub(super) enum OverlapSeed {
    NotNeeded,
    Bytes(Arc<[u8]>),
    Refused,
}

#[cfg(test)]
impl OverlapSeed {
    pub(super) fn bytes(self) -> Option<Arc<[u8]>> {
        match self {
            OverlapSeed::Bytes(bytes) => Some(bytes),
            _ => None,
        }
    }
}

/// The CPU seed for a pass whose tight rows an earlier
/// surface wrote: the standing overlay's bytes under
/// the target's own descriptor, materialising only the
/// standing slots its tight rows touch. Only a required
/// seed is taken: an exempt same-extent reformat loads
/// its own retained image, never the earlier kind's
/// bytes reinterpreted under the new format, and never
/// pays a mid-chain materialisation for them. A
/// required seed that does not spell refuses.
pub(super) fn overlap_seed(
    target: &RttTarget,
    live: &mut [LiveColour],
    materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
) -> Result<OverlapSeed, VulkanError> {
    let earlier: Vec<(TargetSurface, bool)> =
        live.iter().map(|slot| (slot.surface, slot.standing)).collect();
    let need = seed_need(target, &earlier);
    if need != SeedNeed::Required {
        return Ok(OverlapSeed::NotNeeded);
    }
    // One line a class a process, on a bit: the seeded
    // path is eligible and steady, so it formats and
    // locks nothing after the first.
    let unavailable = |bit: u32, class: &'static str| {
        note_once_bit(bit, || {
            format!(
                "overlay seed unavailable class {} need {:?} target [{}] {} {}",
                class,
                need,
                target_shape(target),
                seed_claimer_detail(target, &earlier),
                standing_detail(&earlier)
            )
        });
        OverlapSeed::Refused
    };
    let Some(descriptor) = target_descriptor(target) else {
        return Ok(unavailable(1, "descriptor-unmapped"));
    };
    let standing: Vec<usize> = live
        .iter()
        .enumerate()
        .filter(|(_, slot)| slot.standing)
        .map(|(index, _)| index)
        .collect();
    let standing_surfaces: Vec<TargetSurface> =
        standing.iter().map(|&index| live[index].surface).collect();
    if !exact_overlay_sample(&descriptor, &standing_surfaces) {
        return Ok(unavailable(2, "not-exact"));
    }
    let mut needed: Vec<usize> = Vec::new();
    for &index in &standing {
        if surface_tight_intersects_descriptor(&descriptor, &live[index].surface)
            && live[index].cpu.is_none()
        {
            if live[index].gpu.is_none() {
                return Ok(unavailable(3, "no-image"));
            }
            needed.push(index);
        }
    }
    if !needed.is_empty() {
        let colours: Vec<ColourRef> = needed
            .iter()
            .map(|&index| live[index].gpu.expect("checked above"))
            .collect();
        for (&index, bytes) in needed.iter().zip(materialize(&colours)?) {
            live[index].cpu = Some(bytes);
        }
    }
    let surfaces: Vec<(TargetSurface, &[u8])> = standing
        .iter()
        .map(|&index| {
            (
                live[index].surface,
                live[index].cpu.as_deref().unwrap_or(&[]),
            )
        })
        .collect();
    let Some(bytes) = overlay_seed_bytes(target, &surfaces) else {
        return Ok(unavailable(4, "bytes-refused"));
    };
    note_once_bit(0, || {
        format!(
            "overlay seed need {:?} target [{}] {} {}",
            need,
            target_shape(target),
            seed_claimer_detail(target, &earlier),
            standing_detail(&earlier)
        )
    });
    Ok(OverlapSeed::Bytes(bytes.into()))
}

/// The scratch parts a judged byte space lands
/// through, each part's retained image beside it, or
/// `None` where a part has no GPU image or an encode
/// part the device cannot carry: no encode support, a
/// source no sampled view spells, an extent the
/// dispatch cannot name whole, or a pipeline the cache
/// cannot build - `encode_ready` probes it here, where
/// the CPU overlay can still answer. An identity copy
/// keeps its old judgement whole, extent included.
fn byte_copies(
    parts: &[ByteViewPart],
    gpus: &[Option<ColourRef>],
    support: ConvertSupport,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
) -> Option<Vec<ByteCopy>> {
    let mut copies = Vec::with_capacity(parts.len());
    for part in parts {
        let source = gpus[part.index]?;
        if let Some(spec) = part.encode {
            let pitch_bytes = u64::from(part.pitch_px) * u64::from(part.guest_bpp);
            let end = part.shift
                + u64::from(part.rows.saturating_sub(1)) * pitch_bytes
                + u64::from(part.width) * u64::from(part.guest_bpp);
            if !support.byte_encode
                || (spec.raw_halves
                    && (!support.byte_encode_raw
                        || source.sample_views[1] == vk::ImageView::null()))
                || !source.sampleable
                || (source.kind == ColourKind::Srgb8
                    && source.present_view == vk::ImageView::null())
                || source.width != part.width
                || part.rows > source.height
                || pitch_bytes > u64::from(u32::MAX)
                || end > u64::from(u32::MAX)
                || u64::from(part.width) * u64::from(part.rows) > 65_535 * 64
                || !encode_ready(spec)
            {
                return None;
            }
        }
        copies.push(ByteCopy {
            source,
            guest_bpp: part.guest_bpp,
            pitch_px: part.pitch_px,
            rows: part.rows,
            shift: part.shift,
            encode: part.encode,
        });
    }
    Some(copies)
}

/// The GPU spelling of a required overlap seed, where
/// one serves it exactly: the one touching surface
/// converted through its guest encode and the target
/// descriptor's decode, or standing surfaces copied
/// and encoded in pass order into the scratch byte
/// space and decoded under that descriptor, either
/// writing the attachment the CPU seed's bytes would
/// upload into. Judged only where the CPU seed itself
/// is exact - the same need, descriptor and overlay
/// coverage - so a miss here leaves [`overlap_seed`]
/// to answer whole, refusal included, and no shape
/// seeds on the GPU that the CPU would refuse.
/// Multisampled and raw64 targets keep the CPU seed:
/// their load spells per-sample or raw words no
/// fullscreen decode writes. The pipelines are probed
/// here, where the CPU seed can still answer.
pub(super) fn gpu_seed(
    target: &RttTarget,
    live: &[LiveColour],
    support: ConvertSupport,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    decode_ready: &mut dyn FnMut(GuestDecodeSpec) -> bool,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
) -> Option<SeedPlan> {
    let earlier: Vec<(TargetSurface, bool)> = live
        .iter()
        .map(|slot| (slot.surface, slot.standing))
        .collect();
    if seed_need(target, &earlier) != SeedNeed::Required {
        return None;
    }
    let kind = ColourKind::of(target);
    if kind == ColourKind::Raw64 || scene_samples(target) != 1 || raw_msaa(target) {
        return None;
    }
    let descriptor = target_descriptor(target)?;
    let standing: Vec<usize> = live
        .iter()
        .enumerate()
        .filter(|(_, slot)| slot.standing)
        .map(|(index, _)| index)
        .collect();
    let surfaces: Vec<TargetSurface> = standing.iter().map(|&index| live[index].surface).collect();
    if !exact_overlay_sample(&descriptor, &surfaces) {
        return None;
    }
    // Every surface the descriptor's tight rows touch
    // must rest on the GPU: a CPU-only surface's bytes
    // are the CPU seed's to compose, and a surface with
    // neither is its refusal to name.
    let touching: Vec<usize> = standing
        .iter()
        .copied()
        .filter(|&index| surface_tight_intersects_descriptor(&descriptor, &live[index].surface))
        .collect();
    if touching.is_empty() || touching.iter().any(|&index| live[index].gpu.is_none()) {
        return None;
    }
    // A float attachment seeds half texels whole, so
    // only a float descriptor spells it; a byte
    // attachment takes the quantised byte whatever
    // descriptor names it, wide lanes included, as
    // the CPU seed decodes them to the byte seam.
    let float_output = kind == ColourKind::Float16;
    if float_output
        && !matches!(
            descriptor.base_format,
            0x0b | 0x11 | 0x12 | 0x19 | 0x1a | 0x9a
        )
    {
        return None;
    }
    // A wide descriptor's sampled conversion and
    // decode pipelines write half texels whole, signed
    // and HDR lanes unclamped, so over a byte
    // attachment they would draw through a half-texel
    // pass into a byte framebuffer. The seed decode
    // writes byte texels instead, spelling the CPU
    // seed's byte decode lane for lane: the signed
    // lanes raw, by their integer form or by a scaled
    // lane whose value never ties, S5S5U6 by its
    // tabled bytes, and the float lanes clamped to
    // the byte with the CPU round whole. Every wide
    // spelling a target descriptor can name is one
    // of these, so none keeps the CPU seed for its
    // width alone.
    let wide_byte_seed = !float_output
        && matches!(
            descriptor.base_format,
            0x01 | 0x06 | 0x08 | 0x0a | 0x0d | 0x10 | 0x0b | 0x11 | 0x12 | 0x19 | 0x1a | 0x9a
        );
    if descriptor_is_wide(descriptor.base_format) && !float_output && !wide_byte_seed {
        return None;
    }
    // F16, F16F16 and F32 guest texels can spell a
    // NaN, whose sign and payload the CPU seed carries
    // into the half texel whole; a fragment store of
    // the same NaN canonicalises it, so the seed
    // decode writes the half bits through the
    // attachment's integer view instead, where the
    // device carries that spelling. The packed float
    // descriptors spell no NaN - every lane is a
    // finite small float - and seed through the float
    // decode as before. A device without the raw
    // spelling keeps the CPU seed whole.
    let raw_seed = float_output && matches!(descriptor.base_format, 0x0b | 0x11 | 0x12);
    if raw_seed && !support.raw_seed {
        return None;
    }
    // One touching surface converts whole where its
    // texel width spells the descriptor's: no scratch,
    // no copies, the encode and decode replayed per
    // texel exactly as the overlay paints them. A wide
    // byte seed and a raw float seed never convert:
    // the conversion pipeline writes the half texels a
    // sampled wide descriptor spells, canonicalising
    // a NaN on the way, so the decode composite below
    // spells even one touching surface.
    if !wide_byte_seed
        && !raw_seed
        && touching.len() == 1
        && support.shader
        && (!float_output || support.float_shader)
        && let Some(mut spec) = convert_spec(&descriptor, &live[touching[0]].surface)
    {
        let source = live[touching[0]].gpu.expect("checked above");
        if source.sampleable
            && !(source.kind == ColourKind::Srgb8 && source.present_view == vk::ImageView::null())
        {
            spec.float_output = float_output;
            if convert_ready(spec) {
                return Some(SeedPlan::Convert { spec, source });
            }
        }
    }
    // A composite copies and encodes into scratch in
    // pass order, latest writer last, and decodes
    // there; a writer neither spells keeps the CPU
    // seed whole.
    if !support.byte || !support.byte_decode {
        return None;
    }
    let mut spec = guest_decode_spec(&descriptor)?;
    spec.float_texels = float_output && !raw_seed;
    spec.byte_texels = wide_byte_seed;
    spec.raw_texels = raw_seed;
    let parts = guest_decode_parts(&descriptor, &surfaces)?;
    if !decode_range_fits(&descriptor, &parts, support) {
        return None;
    }
    let (parts, _, offset, texel_bytes) = parts;
    // A seed copy or encode names its surface's tight
    // extent whole: a stored grid wider than the
    // surface keeps the CPU seed, as before.
    if parts.iter().any(|part| {
        let slot = &live[standing[part.index]];
        let source = slot.gpu.expect("checked above");
        source.width != slot.surface.width || part.rows > source.height
    }) {
        return None;
    }
    let gpus: Vec<Option<ColourRef>> =
        standing.iter().map(|&index| live[index].gpu).collect();
    let copies = byte_copies(&parts, &gpus, support, encode_ready)?;
    decode_ready(spec).then_some(SeedPlan::Decode {
        copies,
        row_bytes: descriptor.row_bytes,
        offset,
        texel_bytes,
        spec,
    })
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

/// Scenes, draws and bindings the refusal dry-run
/// scans: bounded in work, not scenes alone, so naming
/// masked refusals stays cheap beside the software
/// frame the refusal already pays.
const DRY_RUN_MAX_SCENES: usize = 64;
const DRY_RUN_MAX_DRAWS: usize = 8192;
const DRY_RUN_MAX_BINDINGS: usize = 32_768;

/// The refusal families a chain's scenes spell under the
/// pure early planning gates, one line a family shape
/// with its count: a pass no exact skip serves, target
/// extent, the MSAA
/// sample count and its depth hand-off, and per draw the
/// program, primitive, store window, cull, blend,
/// viewport and sampler gates. The key drops scene and
/// draw indices and addresses, so one refused chain
/// cannot flood the log or spend its dedup cap on
/// spellings of one family. A bounded diagnostic for a
/// chain that already refused, so one log names the
/// refusals the first one masks; it plans nothing on
/// the device and judges no shader, texture-content or
/// attribute gate, and it changes no verdict. A store
/// window's linked spec resolves from the fragment blob
/// alone - the resolution the capture and the link both
/// run, memoised per program - so its counts and values
/// name without linking. Sampler
/// modes are judged on the bound units: which units the
/// linked module declares is the link's to say, and
/// linking here would compile beside the software
/// frame, so a bound unit no program samples can still
/// name its modes; a disabled fragment program's units
/// are not judged, and the vertex label is the sampler
/// state's, as planning spells it.
pub(super) fn dry_run_refusals(
    scenes: &[RenderScene],
    retain_depth: &[bool],
    scene_offset: usize,
) -> Vec<(IneligibleReason, String, String)> {
    // (reason, key, first detail, count), indexed by
    // family shape so counting stays cheap however
    // many spellings one family takes.
    let mut out: Vec<(IneligibleReason, String, String, usize)> = Vec::new();
    let mut index: HashMap<(IneligibleReason, String), usize> = HashMap::new();
    let mut push = |reason: IneligibleReason, key: String, detail: String| {
        match index.get(&(reason, key.clone())) {
            Some(&at) => out[at].3 += 1,
            None => {
                index.insert((reason, key.clone()), out.len());
                out.push((reason, key, detail, 1));
            }
        }
    };
    let colour_read = colour_read_flags(scenes);
    let mut draws_seen = 0usize;
    let mut bindings_seen = 0usize;
    // Linked store specs by fragment program identity:
    // the capture shares one Arc per program, and the
    // scenes outlive the scan, so identity names it.
    let mut store_specs: HashMap<(usize, usize), Vec<vitars_shader::module::MemWindow>> =
        HashMap::new();
    'scenes: for (at, scene) in scenes.iter().take(DRY_RUN_MAX_SCENES).enumerate() {
        let index = scene_offset + at;
        // An exact skip refuses nothing and judges no
        // binding; a pass no exact skip serves names its
        // class and values, and its draws are still judged
        // below where a target lets them be.
        match chain_pass(
            scene,
            retain_depth.get(at).copied().unwrap_or(false),
            colour_read.get(at).copied().unwrap_or(false),
        ) {
            ChainPass::Skip => continue,
            ChainPass::Refuse(class) => {
                let effective = scene
                    .draws
                    .iter()
                    .filter(|draw| draw_rasterises(scene, draw))
                    .count();
                let target_key = scene
                    .target
                    .as_ref()
                    .map_or_else(|| "none".to_string(), target_shape_key);
                let target = scene
                    .target
                    .as_ref()
                    .map_or_else(|| "none".to_string(), target_shape);
                push(
                    IneligibleReason::ChainShape,
                    format!(
                        "pass class {} draws {} effective {} depth_named {} zls {:#x} target [{}]",
                        class,
                        scene.draws.len(),
                        effective,
                        scene.depth_addr != 0,
                        scene.zls_control,
                        target_key
                    ),
                    format!(
                        "scene {index} pass class {} draws {} effective {} depth {:#x} stencil {:#x} zls {:#x} target [{}]",
                        class,
                        scene.draws.len(),
                        effective,
                        scene.depth_addr,
                        scene.stencil_addr,
                        scene.zls_control,
                        target
                    ),
                );
            }
            ChainPass::Draw => {}
        }
        let Some(target) = scene.target.as_ref() else {
            continue;
        };
        let (stored_width, stored_height) = stored_extent(target);
        if target.width == 0
            || target.height == 0
            || stored_width > vitars_platform::gpu::MAX_SURFACE_EXTENT
            || stored_height > vitars_platform::gpu::MAX_SURFACE_EXTENT
        {
            push(
                IneligibleReason::ResourceLimit,
                format!("target [{}]", target_shape_key(target)),
                format!("scene {index} target [{}]", target_shape(target)),
            );
        }
        let skipped =
            |draw: &GxmDraw| !draw_rasterises_in(draw, target.width, target.height);
        if scene_draws_anything(scene, target.width, target.height) {
            let samples = if vitars_platform::gpu::raw64_color_format(target.format) {
                Some(1)
            } else {
                target_sample_count(
                    target.multisample,
                    target.msaa_downscale,
                    vitars_platform::knobs::msaa_mode(),
                )
            };
            if samples.is_none() {
                push(
                    IneligibleReason::TargetMsaa,
                    format!("target [{}]", target_shape_key(target)),
                    format!("scene {index} target [{}]", target_shape(target)),
                );
            }
        }
        for (draw_index, draw) in scene.draws.iter().enumerate() {
            draws_seen += 1;
            if draws_seen > DRY_RUN_MAX_DRAWS {
                break 'scenes;
            }
            if skipped(draw) {
                continue;
            }
            let Some(gxp) = draw.gxp.as_ref() else {
                push(
                    IneligibleReason::DrawWithoutGxp,
                    "draw without gxp".to_string(),
                    format!("scene {index} draw {draw_index}"),
                );
                continue;
            };
            if !matches!(
                gxp.primitive,
                0x0000_0000 | 0x0400_0000 | 0x0800_0000 | 0x0C00_0000 | 0x1000_0000 | 0x1400_0000
            ) {
                push(
                    IneligibleReason::Primitive,
                    format!("primitive {:#x}", gxp.primitive),
                    format!(
                        "scene {index} draw {draw_index} primitive {:#x}",
                        gxp.primitive
                    ),
                );
            }
            let linked_store = store_specs
                .entry((
                    Arc::as_ptr(&gxp.fprog) as *const u8 as usize,
                    gxp.fprog.len(),
                ))
                .or_insert_with(|| {
                    vitars_shader::store_windows_for_fragment_blob(&gxp.fprog)
                });
            if !gxp.frag_store_windows.is_empty() || !linked_store.is_empty() {
                let (key, detail) =
                    store_window_detail(&gxp.frag_store_windows, linked_store);
                push(
                    IneligibleReason::StoreWindow,
                    key,
                    format!("scene {index} draw {draw_index} {detail}"),
                );
            }
            if !matches!(gxp.primitive, 0x0400_0000 | 0x0800_0000 | 0x1400_0000)
                && cull_flags(effective_cull_mode(&draw.space, gxp.cull_mode)).is_none()
            {
                push(
                    IneligibleReason::BlendState,
                    format!("cull mode {}", gxp.cull_mode),
                    format!(
                        "scene {index} draw {draw_index} cull mode {}",
                        gxp.cull_mode
                    ),
                );
            }
            // The determinable unused-equation cases only:
            // a dual-source or dest blend replacing the guest
            // equations is the link's to say, and linking
            // here would compile beside the software frame.
            let colour = ColourKind::of(target);
            if !guest_blend_state_spellable(
                gxp.blend_state,
                gxp.fragment_program_enabled,
                colour == ColourKind::Raw64,
                colour.alpha_single(target),
                false,
                false,
            ) {
                push(
                    IneligibleReason::BlendState,
                    format!("blend state {:?}", gxp.blend_state),
                    format!(
                        "scene {index} draw {draw_index} blend state {:?}",
                        gxp.blend_state
                    ),
                );
            }
            if planned_viewport(gxp, target.width, target.height).is_none() {
                push(
                    IneligibleReason::Viewport,
                    format!(
                        "viewport {:?} target {}x{}",
                        gxp.viewport, target.width, target.height
                    ),
                    format!(
                        "scene {index} draw {draw_index} viewport {:?} target {}x{}",
                        gxp.viewport, target.width, target.height
                    ),
                );
            }
            for (vertex, bound) in gxp
                .textures
                .iter()
                .filter(|_| gxp.fragment_program_enabled)
                .map(|bound| (false, bound))
                .chain(gxp.vertex_textures.iter().map(|bound| (true, bound)))
            {
                bindings_seen += 1;
                if bindings_seen > DRY_RUN_MAX_BINDINGS {
                    break 'scenes;
                }
                if address_mode(bound.tex.addr_mode_u).is_none()
                    || address_mode(bound.tex.addr_mode_v).is_none()
                {
                    push(
                        IneligibleReason::SamplerState,
                        format!(
                            "vertex {} addr_modes {} {}",
                            vertex, bound.tex.addr_mode_u, bound.tex.addr_mode_v
                        ),
                        format!(
                            "scene {index} draw {draw_index} vertex {} addr_modes {} {}",
                            vertex, bound.tex.addr_mode_u, bound.tex.addr_mode_v
                        ),
                    );
                }
            }
        }
    }
    out.into_iter()
        .map(|(reason, key, detail, count)| {
            let detail = if count > 1 {
                format!("{detail} count {count}")
            } else {
                detail
            };
            (reason, key, detail)
        })
        .collect()
}

/// Note the dry-run families for `scenes` (whose first
/// scene is chain scene `scene_offset`), each once per
/// family shape.
pub(super) fn note_dry_run_refusals(
    scenes: &[RenderScene],
    retain_depth: &[bool],
    scene_offset: usize,
) {
    for (reason, key, detail) in dry_run_refusals(scenes, retain_depth, scene_offset) {
        note_refusal_keyed(reason, format!("dry-run {key}"), || {
            format!("dry-run {detail}")
        });
    }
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

/// Whether sampling this texture in its own scene refuses:
/// unwritten guest bytes name pixels only the GPU holds,
/// and the scene's colour target is written by its own
/// draws, so either would bind stale bytes. Overlap with
/// the scene's depth or stencil plane alone does not: a
/// written descriptor's decoded snapshot is the guest data
/// at bind time - a recycled G-buffer allocation now
/// serving as depth, or a plane guest writeback filled -
/// and the upload carries that snapshot while the depth
/// attachment is a separate image.
pub(super) fn own_surface_sample_refused(texture: &GxmTexture, target_addr: u32, target_bytes: u64) -> bool {
    // Unwritten bytes alone do not refuse: a placeholder or
    // not-yet-streamed texture's decoded snapshot is guest
    // truth, and any surface that could claim the range was
    // substituted or checked before planning. Only sampling
    // the scene's own colour target binds stale bytes.
    ranges_overlap(
        texture.data_addr,
        texture_guest_bytes(texture),
        target_addr,
        target_bytes,
    )
}

/// The GPU conversion answering `texture` over `surfaces`
/// in pass order, where one spells it exactly: the one
/// surface whose tight rows the descriptor wholly names
/// through the conversion shader, or a byte view of
/// the surfaces under it through copies and guest
/// encodes. `gpus` aligns with `surfaces` and
/// `claiming` is the latest surface whose priced range
/// overlaps the descriptor; a part with no GPU image,
/// a device that cannot carry the conversion, a
/// declared mip chain the candidate's image cannot
/// generate as the upload generated it, or a pipeline
/// the cache cannot build - the probes here, where the
/// CPU overlay can still answer - leaves the overlay
/// to it. Each candidate is judged against the chain
/// on its own image format, so a spelling whose image
/// cannot carry the chain falls through to the next.
pub(super) fn convert_bind(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    gpus: &[Option<ColourRef>],
    claiming: Option<usize>,
    support: ConvertSupport,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    decode_ready: &mut dyn FnMut(GuestDecodeSpec) -> bool,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
) -> Option<ConvertBind> {
    if support.shader
        && (!descriptor_is_wide(texture.base_format) || support.float_shader)
        && let Some(claiming) = claiming
    {
        let attempt = |index: usize,
                       ready: &mut dyn FnMut(ColourConvertSpec) -> bool|
         -> Option<ConvertBind> {
            let gpu = gpus[index]?;
            // An sRGB surface converts from its UNORM view,
            // so the shader recovers the raw bytes the
            // readback held; without that view the overlay
            // answers.
            if !gpu.sampleable
                || (gpu.kind == ColourKind::Srgb8
                    && gpu.present_view == vk::ImageView::null())
            {
                return None;
            }
            let spec = convert_spec(texture, &surfaces[index])?;
            // A byte-mapped conversion replays one
            // surface's byte space and zeroes its padding:
            // another surface whose tight rows the
            // descriptor touches may have written bytes
            // in that drift, which only the composite
            // overlay spells.
            if spec.byte_map != [0; 4]
                && surfaces.iter().enumerate().any(|(other, surface)| {
                    other != index && surface_tight_intersects_descriptor(texture, surface)
                })
            {
                return None;
            }
            ready(spec).then_some(ConvertBind::Shader { spec, source: gpu })
        };
        // The claiming surface first: where it converts,
        // its tight rows cover the descriptor whole and no
        // later surface overlaps it, so it is the writer.
        if let Some(bind) = attempt(claiming, convert_ready)
            && chain_honoured(texture, &bind, support)
        {
            return Some(bind);
        }
        // Otherwise the writer is the latest surface whose
        // tight rows the descriptor actually touches - a
        // neighbouring surface may claim the priced range
        // through its padding alone. Only that surface may
        // convert: an earlier one would ignore the bytes
        // it overwrote, and a composite no one surface
        // covers keeps the overlay.
        if let Some(writer) = (0..=claiming)
            .rev()
            .find(|&index| surface_tight_intersects_descriptor(texture, &surfaces[index]))
            && writer != claiming
            && let Some(bind) = attempt(writer, convert_ready)
            && chain_honoured(texture, &bind, support)
        {
            return Some(bind);
        }
    }
    if support.byte
        && byte_view_supported(texture, support)
        && let Some(parts) = byte_view_parts(texture, surfaces)
        && let Some(bind) = byte_bind(texture, gpus, parts, Vec::new(), None, support, encode_ready)
        && chain_honoured(texture, &bind, support)
    {
        return Some(bind);
    }
    // No image format spells the descriptor whole, or
    // this device cannot sample the one that does: the
    // guest decode pass replays the reconstruction's
    // decode over the same copies, probed here where
    // the CPU overlay can still answer.
    if support.byte
        && support.byte_decode
        && let Some(spec) = guest_decode_spec(texture)
        && let Some(parts) = guest_decode_parts(texture, surfaces)
        && decode_range_fits(texture, &parts, support)
        && decode_ready(spec)
        && let Some(bind) =
            byte_bind(texture, gpus, parts, Vec::new(), Some(spec), support, encode_ready)
        && chain_honoured(texture, &bind, support)
    {
        return Some(bind);
    }
    None
}

/// Whether `bind`'s image generates `texture`'s
/// declared mip chain as the reconstructed upload
/// generated it, or the descriptor declares none the
/// conversion owes. The image format is the
/// conversion's own: a shader conversion's attachment
/// format, a decode's likewise, and a plain byte
/// view's sampled format, which is its image whole.
fn chain_honoured(texture: &GxmTexture, bind: &ConvertBind, support: ConvertSupport) -> bool {
    let image_format = match bind {
        ConvertBind::Shader { spec, .. } => convert_format(*spec),
        ConvertBind::Byte {
            decode: Some(spec), ..
        } => guest_decode_format(*spec),
        ConvertBind::Byte { format, .. } => *format,
    };
    convert_chain_levels(texture, image_format, support).is_some()
}

/// Whether the descriptor's byte space in scratch -
/// offset, pitched rows, tight last row, and the word
/// its last byte names - fits the storage range one
/// decode binding may name and the push constants'
/// offset arithmetic.
fn decode_range_fits(
    texture: &GxmTexture,
    parts: &(Vec<ByteViewPart>, u32, u64, u32),
    support: ConvertSupport,
) -> bool {
    let end = parts.2 as u128
        + u128::from(texture.height.saturating_sub(1)) * u128::from(texture.row_bytes)
        + u128::from(texture.width) * u128::from(parts.3)
        + 3;
    end <= u128::from(support.byte_decode_range.min(u64::from(u32::MAX)))
}

/// Whether the device carries the image format this
/// descriptor's byte view samples through, judged at
/// substitution where the CPU overlay can still answer:
/// the narrow lane formats apart from the four-lane
/// view, so a device missing one never refuses a chain
/// the overlay would have drawn.
fn byte_view_supported(texture: &GxmTexture, support: ConvertSupport) -> bool {
    match texture.base_format {
        0x00 | 0x01 | 0x07 | 0x08 => support.byte_lane,
        0x0a | 0x10 | 0x1d => support.byte_word_snorm,
        0x0b | 0x11 | 0x1b => support.byte_word_float,
        0x12 => support.byte_float32,
        _ => true,
    }
}

/// A byte-view bind from its judged parts: each part's
/// retained image, the sample format the descriptor's
/// seam spells, and the plane patch a mixed descriptor
/// carries over the copies. A part with no GPU image
/// leaves the overlay to answer.
fn byte_bind(
    texture: &GxmTexture,
    gpus: &[Option<ColourRef>],
    (parts, components, offset, texel_bytes): (Vec<ByteViewPart>, u32, u64, u32),
    patch: Vec<PlanePatchGroup>,
    decode: Option<GuestDecodeSpec>,
    support: ConvertSupport,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
) -> Option<ConvertBind> {
    let copies = byte_copies(&parts, gpus, support, encode_ready)?;
    // A decode writes the reconstruction's image: half
    // texels for a float spelling, the byte image
    // sampled through its sRGB view under gamma. The
    // plain byte view samples the guest lanes' own
    // image format through its routing.
    let format = if let Some(spec) = decode {
        if spec.float_output() {
            vk::Format::R16G16B16A16_SFLOAT
        } else if texture.gamma {
            vk::Format::R8G8B8A8_SRGB
        } else {
            vk::Format::R8G8B8A8_UNORM
        }
    } else {
        match texture.base_format {
            0x00 => vk::Format::R8_UNORM,
            0x01 => vk::Format::R8_SNORM,
            0x07 => vk::Format::R8G8_UNORM,
            0x08 => vk::Format::R8G8_SNORM,
            0x0d => vk::Format::R8G8B8A8_SNORM,
            0x0a => vk::Format::R16_SNORM,
            0x0b => vk::Format::R16_SFLOAT,
            0x10 => vk::Format::R16G16_SNORM,
            0x11 => vk::Format::R16G16_SFLOAT,
            0x1d => vk::Format::R16G16B16A16_SNORM,
            0x12 => vk::Format::R32_SFLOAT,
            _ => match texture.texel {
                TexelSeam::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
                TexelSeam::Rg32Float => vk::Format::R32G32_SFLOAT,
                _ if texture.gamma => vk::Format::R8G8B8A8_SRGB,
                _ => vk::Format::R8G8B8A8_UNORM,
            },
        }
    };
    Some(ConvertBind::Byte {
        copies,
        row_bytes: texture.row_bytes,
        components,
        offset,
        texel_bytes,
        format,
        patch,
        decode,
    })
}

/// The GPU mixed reconstruction answering `texture`
/// under a judged `plan`: the byte view of the colour
/// surfaces, patched with the plan's plane guest bytes
/// from the retained depth images `plane_source` names.
/// `None` where no byte view spells the colour part, a
/// writer's image is not held, or the patch passes its
/// bound - the CPU mixed reconstruction answers then,
/// exactly as before.
pub(super) fn mixed_byte_bind(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    gpus: &[Option<ColourRef>],
    plan: &MixedPlan,
    support: ConvertSupport,
    plane_source: &mut dyn FnMut(&PlaneWriter, bool) -> Option<PlaneSource>,
    decode_ready: &mut dyn FnMut(GuestDecodeSpec) -> bool,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
) -> Option<ConvertBind> {
    if !support.byte {
        return None;
    }
    let desc_tight = texture.width as usize * descriptor_bytes(texture.base_format)?;
    if desc_tight == 0 {
        return None;
    }
    // The injections' guest intervals: a segment sits in
    // one descriptor row, at its tight offset there.
    let injected: Vec<(u128, u128)> = plan
        .injections
        .iter()
        .flat_map(|injection| &injection.segments)
        .map(|&(dst, _, len)| {
            let start = texture.data_addr as u128
                + (dst / desc_tight) as u128 * texture.row_bytes as u128
                + (dst % desc_tight) as u128;
            (start, start + len as u128)
        })
        .collect();
    if byte_view_supported(texture, support)
        && let Some(parts) = byte_view_parts_mixed(texture, surfaces, &injected)
        && let Some(patch) = plane_patch_groups(texture, plan, parts.2, plane_source)
        && let Some(bind) = byte_bind(texture, gpus, parts, patch, None, support, encode_ready)
        && chain_honoured(texture, &bind, support)
    {
        return Some(bind);
    }
    // The mixed spelling no image format spells whole
    // decodes over the patched scratch the same way.
    if support.byte_decode
        && let Some(spec) = guest_decode_spec(texture)
        && let Some(parts) = guest_decode_parts_mixed(texture, surfaces, &injected)
        && decode_range_fits(texture, &parts, support)
        && decode_ready(spec)
        && let Some(patch) = plane_patch_groups(texture, plan, parts.2, plane_source)
        && let Some(bind) = byte_bind(texture, gpus, parts, patch, Some(spec), support, encode_ready)
        && chain_honoured(texture, &bind, support)
    {
        return Some(bind);
    }
    None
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
