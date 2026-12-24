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
    depth_addr: u32,
    stencil_addr: u32,
    width: u32,
    height: u32,
    scale_x: u32,
    scale_y: u32,
    colour_addr: u32,
    /// Live colour slots from this index drew after the
    /// plane: the pass's own colour drew before its
    /// depth store, so it is not among them.
    live_after: usize,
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
fn exact_depth_claim(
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
fn surface_shape_key(surface: &TargetSurface) -> String {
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
fn texture_shape_key(texture: &GxmTexture) -> String {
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
fn surface_detail(surface: &TargetSurface) -> String {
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
fn note_mixed_depth_overlap(texture: &GxmTexture, range: u64, writers: &[ByteWriter]) {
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
fn convert_bind(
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
fn mixed_byte_bind(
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
fn note_materialisation(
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

/// `scene` with every texture naming already-drawn targets
/// served from those surfaces instead of the stale guest
/// bytes: bound directly from the retained GPU image where
/// the descriptor spells it exactly, and carrying the
/// overlay of materialised bytes where it spells another
/// view. A descriptor crossing from the overlay into an
/// earlier plane carries the mixed reconstruction instead,
/// its plane bytes crossed through `plane_bytes` as colour
/// crosses through `materialize`; `writers` is the mixed
/// byte space [`byte_writers`] spelled for the passes
/// before this scene, its colour indices naming the
/// standing surfaces in their order; `earlier_planes`
/// spells those passes' planes for the window, exact
/// depth and unanswered-claim judgements. A target a
/// later depth store superseded no longer stands as the
/// surface's colour and does not substitute: a claim
/// only it answers refuses. Sampler
/// state - filters, address modes, gamma, declared
/// levels - is the guest binding's own and stays. The
/// scene clones only where CPU bytes or a window fill
/// replace captured state; a direct bind alone borrows it
/// whole.
#[cfg(test)]
pub(super) fn substitute_rendered<'a>(
    scene: &'a RenderScene,
    live: &mut [LiveColour],
    retained: &mut RetainedTargets,
    materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    support: ConvertSupport,
    writers: &[ByteWriter],
    plane_bytes: &dyn Fn(&PlaneRequest<'_>) -> Result<Option<PlaneBytes>, VulkanError>,
) -> PlanResult<(std::borrow::Cow<'a, RenderScene>, DirectBinds)> {
    substitute_rendered_with_specs(
        scene,
        live,
        retained,
        materialize,
        convert_ready,
        support,
        writers,
        &[],
        plane_bytes,
        &mut |_, _| None,
        &mut |_| false,
        &mut |_| false,
        &mut SelfWindowSpecCache::default(),
    )
    .map(|(scene, direct, _, _)| (scene, direct))
}

/// [`substitute_rendered`] spelling self windows through
/// the chain's cache, shared across its scenes.
#[allow(clippy::too_many_arguments)]
pub(super) fn substitute_rendered_with_specs<'a>(
    scene: &'a RenderScene,
    live: &mut [LiveColour],
    retained: &mut RetainedTargets,
    materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    support: ConvertSupport,
    writers: &[ByteWriter],
    earlier_planes: &[EarlierPlane],
    plane_bytes: &dyn Fn(&PlaneRequest<'_>) -> Result<Option<PlaneBytes>, VulkanError>,
    plane_source: &mut dyn FnMut(&PlaneWriter, bool) -> Option<PlaneSource>,
    decode_ready: &mut dyn FnMut(GuestDecodeSpec) -> bool,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
    self_specs: &mut SelfWindowSpecCache,
) -> PlanResult<(std::borrow::Cow<'a, RenderScene>, DirectBinds, WindowFills, ClaimedStats)> {
    // Standing surfaces in pass order, by live index.
    let standing: Vec<usize> = live
        .iter()
        .enumerate()
        .filter(|(_, slot)| slot.standing)
        .map(|(index, _)| index)
        .collect();
    let overlaps = |addr: u32, range: u64, surface: &TargetSurface| {
        ranges_overlap(
            addr,
            range,
            surface.addr,
            surface_bytes(surface.stride_px, surface.width, surface.height, surface.format),
        )
    };
    // Clone only when a window or binding could actually
    // take a substitution (or the inexact-overlay refusal):
    // a pass sampling nothing this frame rendered and no
    // retained surface is the scene as captured.
    let touches = scene
        .draws
        .iter()
        .filter(|draw| draw_rasterises(scene, draw))
        .filter_map(|draw| draw.gxp.as_ref())
        .any(|gxp| {
            gxp.mem_windows
                .iter()
                .chain(gxp.frag_mem_windows.iter())
                .any(|window| {
                    // A window over an earlier plane or a
                    // non-raw64 colour surface refuses
                    // below; a window over a standing raw64
                    // surface fills from it. Either way the
                    // scene is substitution's to judge.
                    earlier_planes.iter().any(|plane| {
                        plane.ranges.iter().any(|&(addr, bytes)| {
                            window_overlaps(window, addr, bytes)
                        })
                    }) || live.iter().any(|slot| {
                        overlaps(window.0, window.1.len() as u64, &slot.surface)
                            && (!vitars_platform::gpu::raw64_color_format(slot.surface.format)
                                || slot.standing)
                    })
                })
                || gxp
                    .textures
                    .iter()
                    .chain(gxp.vertex_textures.iter())
                    .any(|bound| {
                        let range = texture_guest_bytes(&bound.tex);
                    live.iter()
                        .any(|slot| overlaps(bound.tex.data_addr, range, &slot.surface))
                        || writers.iter().any(|writer| match writer {
                            ByteWriter::Plane { ranges, .. } => ranges.iter().any(
                                |&(addr, bytes)| {
                                    ranges_overlap(bound.tex.data_addr, range, addr, bytes)
                                },
                            ),
                            ByteWriter::Colour(_) => false,
                        })
                        || (bound.tex.guest_bytes_unwritten
                            && retained.images.keys().any(|key| {
                                ranges_overlap(
                                    bound.tex.data_addr,
                                    range,
                                    key.0,
                                    surface_bytes(key.3, key.1, key.2, key.4),
                                )
                            }))
                })
        });
    if !touches {
        return Ok((
            std::borrow::Cow::Borrowed(scene),
            Vec::new(),
            Vec::new(),
            ClaimedStats::default(),
        ));
    }
    // Claimed bindings this scene serves from an earlier
    // surface, and the binding sets among them.
    let mut claimed = ClaimedStats::default();
    // A claimed binding counts whole; its binding set
    // counts distinct where the scan first memoises it.
    macro_rules! count_claimed {
        ($flag:expr, $distinct:expr) => {
            if $flag {
                claimed.claimed_bindings += 1;
                if $distinct {
                    claimed.distinct_claimed += 1;
                }
            }
        };
    }
    // One binding's verdict from the scan: bind the GPU
    // image, substitute reconstructed bytes, or leave the
    // captured binding standing.
    enum Action {
        Direct,
        Cpu(Texels),
        Leave,
    }
    // The same verdict with the bind it pushes, held a
    // binding set a scene: the standing and retained
    // surfaces do not change during the scan (only CPU
    // bytes fill in, which the first judgement already
    // materialised), so identity (Arc, stage, slot)
    // names the verdict exactly, failures included -
    // the convert and overlay memos below hold successes
    // alone, so a spelling neither answers was re-judged
    // a draw. The self-window verdict varies by draw and
    // stands outside this memo, judged before it a
    // binding; a refusal returns whole and is never held.
    #[derive(Clone)]
    enum MemoAction {
        Direct(SampleBind, bool),
        Cpu(Texels, bool),
        Leave(bool),
    }
    let mut action_memo: vitars_platform::fasthash::FxHashMap<(usize, bool, usize), MemoAction> =
        vitars_platform::fasthash::FxHashMap::default();
    let mut action_pins: Vec<Arc<[GxpTex]>> = Vec::new();
    // One reconstruction per descriptor spelling a scene:
    // a lighting pass binding the same G-buffer surface in
    // many draws shares the one Texels handle, so neither
    // the per-texel reconstruction nor the texture cache's
    // byte compare repeats per binding. The standing and
    // retained surfaces do not change during this scan, so
    // the descriptor fields alone key the result; the tag
    // separates a live overlay from a retained one.
    type OverlayKey = [u64; 12];
    let mut overlay_memo: vitars_platform::fasthash::FxHashMap<OverlayKey, Texels> =
        vitars_platform::fasthash::FxHashMap::default();
    // Plane guest bytes crossed for this scene's mixed
    // reconstructions, by writer: only the ranges each
    // plan injects cross, and a later binding injecting
    // the same writer crosses only what the cache does
    // not already hold.
    let mut plane_cache: Vec<(PlaneWriter, PlaneBytes)> = Vec::new();
    // Conversions memoise the same way: one spelling a
    // scene converts once however many draws bind it, and
    // planning dedupes the converted image by its sources.
    let mut convert_memo: vitars_platform::fasthash::FxHashMap<OverlayKey, SampleBind> =
        vitars_platform::fasthash::FxHashMap::default();
    let overlay_key = |retained: bool, tex: &GxmTexture| -> OverlayKey {
        [
            retained as u64,
            tex.data_addr as u64,
            tex.width as u64,
            tex.height as u64,
            tex.row_bytes as u64,
            tex.base_format as u64,
            tex.swizzle as u64,
            tex.faces as u64,
            tex.levels as u64,
            tex.gamma as u64
                | (tex.guest_bytes_unwritten as u64) << 1
                | (tex.compressed.is_some() as u64) << 2
                | (tex.planar_yuv.is_some() as u64) << 3
                | (tex.raw.is_some() as u64) << 4
                | (raw_payload_is_identity(tex) as u64) << 5
                | (tex.mip_filter as u64) << 6,
            tex.texel as u64,
            // The guest chain below level 0, by shape:
            // a spelling carrying one keeps the CPU
            // reconstruction where the same spelling
            // without it converts and generates, so the
            // memo must not serve either verdict for both.
            tex.guest_mips
                .as_ref()
                .map_or(0, |mips| ((mips.levels as u64) << 32) | mips.bytes as u64),
        ]
    };
    // Standing surfaces and their GPU images, collected
    // once: neither changes during the scan (only a slot's
    // materialised CPU bytes fill in), so rebuilding these
    // vectors per binding was pure allocation.
    let standing_surfaces: Vec<TargetSurface> =
        standing.iter().map(|&index| live[index].surface).collect();
    let standing_gpus: Vec<Option<ColourRef>> =
        standing.iter().map(|&index| live[index].gpu).collect();
    let mut direct: DirectBinds = Vec::new();
    let mut actions: Vec<(usize, bool, usize, Action)> = Vec::new();
    let mut clone_needed = false;
    let mut drawn = DrawnRects::default();
    let own = scene
        .target
        .as_ref()
        .map(|target| (scene_samples(target), ColourKind::of(target)));
    for (draw_index, draw) in scene.draws.iter().enumerate() {
        if !draw_rasterises(scene, draw) {
            continue;
        }
        let Some(gxp) = draw.gxp.as_ref() else {
            if let Some(target) = scene.target.as_ref() {
                drawn.push_draw(draw, target.width, target.height);
            }
            continue;
        };
        for (vertex, bound_textures) in [(false, &gxp.textures), (true, &gxp.vertex_textures)] {
            for (binding_index, bound) in bound_textures.iter().enumerate() {
                let tex = &bound.tex;
                // A window of this pass's own target the
                // pass wrote, or reads under its own
                // pixels, converts from the attachment:
                // no earlier answer substitutes for it,
                // and the descriptor keeps the window
                // geometry planning judges by.
                if let (Some(target), Some((samples, kind))) = (scene.target.as_ref(), own)
                    && self_specs.wins(
                        bound_textures,
                        vertex,
                        binding_index,
                        target,
                        samples,
                        kind,
                        false,
                        &drawn,
                        draw,
                    )
                {
                    direct.push((draw_index, vertex, bound.unit as u32, SampleBind::Earlier));
                    actions.push((draw_index, vertex, binding_index, Action::Leave));
                    continue;
                }
                let action_key = (
                    Arc::as_ptr(bound_textures) as *const GxpTex as usize,
                    vertex,
                    binding_index,
                );
                match action_memo.get(&action_key) {
                    Some(MemoAction::Direct(bind, claimed_flag)) => {
                        count_claimed!(*claimed_flag, false);
                        direct.push((draw_index, vertex, bound.unit as u32, bind.clone()));
                        actions.push((draw_index, vertex, binding_index, Action::Direct));
                        continue;
                    }
                    Some(MemoAction::Cpu(bytes, claimed_flag)) => {
                        count_claimed!(*claimed_flag, false);
                        clone_needed = true;
                        direct.push((
                            draw_index,
                            vertex,
                            bound.unit as u32,
                            SampleBind::Earlier,
                        ));
                        actions.push((
                            draw_index,
                            vertex,
                            binding_index,
                            Action::Cpu(bytes.clone()),
                        ));
                        continue;
                    }
                    Some(MemoAction::Leave(claimed_flag)) => {
                        count_claimed!(*claimed_flag, false);
                        actions.push((draw_index, vertex, binding_index, Action::Leave));
                        continue;
                    }
                    None => action_pins.push(bound_textures.clone()),
                }
                // A depth or stencil plane descriptor is a
                // colour sample only when it names a colour
                // target exactly, at its base: a U8 surface's
                // own texture form is the stencil plane's
                // shape too, and the address is what tells
                // them apart. Any other plane-shaped
                // descriptor is the retained surface's to
                // answer at plan time, converted.
                let plane_shaped = depth_sample_shape(tex, false).is_some();
                let range = texture_guest_bytes(tex);
                // The latest standing surface claiming this
                // descriptor, priced range and all.
                let claiming = standing
                    .iter()
                    .rev()
                    .copied()
                    .find(|&index| overlaps(tex.data_addr, range, &live[index].surface));
                let at_live_base = standing
                    .iter()
                    .any(|&index| live[index].surface.addr == tex.data_addr);
                let depth_exact = plane_shaped
                    && exact_depth_claim(tex, earlier_planes, live);
                // A plane-shaped descriptor away from every
                // live colour base whose tight rows touch
                // live colour reads those bytes, not a
                // plane, unless it samples an earlier plane
                // exactly with nothing writing over it:
                // leaving it to the depth conversion would
                // bind a retained plane the colour
                // overwrote.
                if plane_shaped
                    && !at_live_base
                    && !depth_exact
                    && standing_surfaces
                        .iter()
                        .any(|surface| surface_tight_intersects_descriptor(tex, surface))
                {
                    note_texture_refusal_keyed(
                        format!(
                            "plane-shaped colour tex [{}] overlay [{}]",
                            texture_shape_key(tex),
                            standing_surfaces
                                .iter()
                                .map(|surface| format!("[{}]", surface_shape_key(surface)))
                                .collect::<Vec<_>>()
                                .join(" ")
                        ),
                        || {
                            // The surfaces its tight rows
                            // touch, whole with their
                            // deltas, and the claiming
                            // surface where one prices it:
                            // the colour the plane reading
                            // would have overwritten.
                            let touching: Vec<String> = standing_surfaces
                                .iter()
                                .filter(|surface| {
                                    surface_tight_intersects_descriptor(tex, surface)
                                })
                                .map(|surface| {
                                    format!(
                                        "[{} delta {}]",
                                        surface_detail(surface),
                                        i64::from(tex.data_addr) - i64::from(surface.addr)
                                    )
                                })
                                .collect();
                            let claiming = claiming.map_or_else(
                                || "none".to_string(),
                                |index| surface_detail(&live[index].surface),
                            );
                            format!(
                                "plane-shaped colour tex {:#x} {}x{} format {:#x} swizzle {:#x} row {} unwritten {} claiming {} touching [{}]",
                                tex.data_addr,
                                tex.width,
                                tex.height,
                                tex.base_format,
                                tex.swizzle,
                                tex.row_bytes,
                                tex.guest_bytes_unwritten,
                                claiming,
                                touching.join(" ")
                            )
                        },
                    );
                    return refuse(IneligibleReason::Texture);
                }
                // A reconstruction this scene already
                // spelled answers whole, mixed tail
                // included: the writers do not change
                // during the scan, so neither does its
                // verdict, and a lighting pass binding one
                // descriptor in many draws pays the mixed
                // judgement once.
                if let Some((bytes, claimed_flag)) = overlay_memo
                    .get(&overlay_key(false, tex))
                    .map(|bytes| (bytes, true))
                    .or_else(|| {
                        overlay_memo
                            .get(&overlay_key(true, tex))
                            .map(|bytes| (bytes, false))
                    })
                {
                    count_claimed!(claimed_flag, true);
                    clone_needed = true;
                    action_memo.insert(
                        action_key,
                        MemoAction::Cpu(bytes.clone(), claimed_flag),
                    );
                    direct.push((draw_index, vertex, bound.unit as u32, SampleBind::Earlier));
                    actions.push((
                        draw_index,
                        vertex,
                        binding_index,
                        Action::Cpu(bytes.clone()),
                    ));
                    continue;
                }
                // A descriptor crossing into an earlier
                // plane is judged against the mixed byte
                // space whole: where a plane byte wrote last
                // and the plan injects it, no direct bind
                // or GPU conversion of the colour surfaces
                // spells those bytes, so the mixed
                // reconstruction - patched byte view where
                // one spells it, CPU below otherwise - is
                // the one answer.
                // Where no plan spells it, the refusal
                // below names it rather than leaving stale
                // guest bytes standing.
                let plane_intersects = writers.iter().any(|writer| match writer {
                    ByteWriter::Plane { ranges, .. } => ranges.iter().any(|&(addr, bytes)| {
                        ranges_overlap(tex.data_addr, range, addr, bytes)
                            && descriptor_tight_intersects_range(tex, addr, bytes)
                    }),
                    ByteWriter::Colour(_) => false,
                });
                let mixed = if plane_intersects && (!plane_shaped || at_live_base) {
                    mixed_overlay_plan(tex, &standing_surfaces, writers)
                } else {
                    None
                };
                let mixed_injects = mixed
                    .as_ref()
                    .is_some_and(|plan| !plan.injections.is_empty());
                // A plane byte in the descriptor's tight
                // rows that no mixed plan spells refuses
                // before any colour answer: a direct bind,
                // conversion or overlay of the colour
                // surfaces alone would ignore the byte the
                // plane wrote last.
                if plane_intersects && mixed.is_none() && (!plane_shaped || at_live_base) {
                    note_mixed_depth_overlap(tex, range, writers);
                    return refuse(IneligibleReason::Texture);
                }
                // Direct binding is the first answer, over
                // every standing surface, not only the
                // claiming one: a neighbour may claim the
                // priced range through its padding while an
                // earlier surface spells the descriptor
                // exactly, and its image binds whole - no
                // conversion, copy or readback link for a
                // zero to hide in - where no later surface's
                // tight rows wrote over the descriptor.
                let direct_at = standing.iter().enumerate().rev().find_map(|(at, &index)| {
                    let gpu = live[index].gpu?;
                    (gpu.direct_view_ready()
                        && direct_sample(tex, &live[index].surface)
                        && !standing[at + 1..].iter().any(|&later| {
                            surface_tight_intersects_descriptor(tex, &live[later].surface)
                        }))
                    .then_some(gpu)
                });
                if !mixed_injects
                    && let Some(gpu) = direct_at
                {
                    count_claimed!(true, true);
                    action_memo.insert(
                        action_key,
                        MemoAction::Direct(SampleBind::Direct(gpu), true),
                    );
                    direct.push((
                        draw_index,
                        vertex,
                        bound.unit as u32,
                        SampleBind::Direct(gpu),
                    ));
                    actions.push((draw_index, vertex, binding_index, Action::Direct));
                    continue;
                }
                // A memoised conversion answers only where a
                // fresh one could: a plane-shaped descriptor
                // away from a live base is the retained
                // depth surface's to answer, however an
                // identical spelling converted before. A
                // mixed spelling memoises its patched byte
                // view the same way: the writers do not
                // change during the scan, so an identical
                // descriptor crosses the same plane bytes.
                if (!plane_shaped || at_live_base)
                    && let Some((bind, claimed_flag)) = convert_memo
                        .get(&overlay_key(false, tex))
                        .map(|bind| (bind, true))
                        .or_else(|| {
                            convert_memo
                                .get(&overlay_key(true, tex))
                                .map(|bind| (bind, false))
                        })
                {
                    count_claimed!(claimed_flag, true);
                    action_memo.insert(
                        action_key,
                        MemoAction::Direct(bind.clone(), claimed_flag),
                    );
                    direct.push((draw_index, vertex, bound.unit as u32, bind.clone()));
                    actions.push((draw_index, vertex, binding_index, Action::Direct));
                    continue;
                }
                // A spelling no view binds directly may still
                // convert on the GPU: a float surface in its
                // own form, or the byte view of the surfaces
                // under it. Either queues behind the writers
                // in this scene's command buffer, where the
                // overlay reconstruction waited a fence and
                // crossed to the CPU. A mixed descriptor
                // converts the same way where its colour part
                // is a byte view: the copies land the colour
                // byte space and the patch writes the plane
                // bytes over it from the retained depth
                // image, so neither surface crosses to the
                // CPU for a boundary tail.
                if !plane_shaped || at_live_base {
                    let claiming_at =
                        claiming.and_then(|index| standing.iter().position(|&held| held == index));
                    let convert = if mixed_injects {
                        mixed.as_ref().and_then(|plan| {
                            mixed_byte_bind(
                                tex,
                                &standing_surfaces,
                                &standing_gpus,
                                plan,
                                support,
                                plane_source,
                                decode_ready,
                                encode_ready,
                            )
                        })
                    } else {
                        convert_bind(
                            tex,
                            &standing_surfaces,
                            &standing_gpus,
                            claiming_at,
                            support,
                            convert_ready,
                            decode_ready,
                            encode_ready,
                        )
                    };
                    if let Some(convert) = convert {
                        let bind = SampleBind::Convert(convert);
                        convert_memo.insert(overlay_key(false, tex), bind.clone());
                        count_claimed!(true, true);
                        action_memo.insert(
                            action_key,
                            MemoAction::Direct(bind.clone(), true),
                        );
                        direct.push((draw_index, vertex, bound.unit as u32, bind));
                        actions.push((draw_index, vertex, binding_index, Action::Direct));
                        continue;
                    }
                }
                if let Some((bytes, claimed_flag)) = overlay_memo
                    .get(&overlay_key(false, tex))
                    .map(|bytes| (bytes, true))
                    .or_else(|| {
                        overlay_memo
                            .get(&overlay_key(true, tex))
                            .map(|bytes| (bytes, false))
                    })
                {
                    count_claimed!(claimed_flag, true);
                    clone_needed = true;
                    action_memo.insert(
                        action_key,
                        MemoAction::Cpu(bytes.clone(), claimed_flag),
                    );
                    direct.push((draw_index, vertex, bound.unit as u32, SampleBind::Earlier));
                    actions.push((
                        draw_index,
                        vertex,
                        binding_index,
                        Action::Cpu(bytes.clone()),
                    ));
                    continue;
                }
                // The live surfaces overlay in pass order: a
                // later pass overwrites its tight rows and
                // the earlier bytes remain elsewhere, so a
                // descriptor naming the old view of a
                // reformatted address reads both. Their bytes
                // materialise on demand and cache in the
                // live slot, so a surface crosses to the CPU
                // at most once a chain.
                // A cheap candidate test before the overlay
                // geometry, a superset of exactness: the
                // descriptor's tight span meets a standing
                // surface's priced range extended by the
                // one grace row past its end. Every byte
                // the overlay covers lies in that extended
                // range of the surface covering it - a
                // tight row, pitch padding, or the grace
                // row - so a composite two surfaces cover
                // between them, far from both bases and
                // contained in neither, still attempts.
                // Every other binding skips the attempt
                // whole instead of allocating its geometry
                // per draw; the shared overlay judgement
                // decides the candidates exactly.
                let desc_bpp = descriptor_bytes(tex.base_format)
                    .unwrap_or_else(|| tex.texel.bytes_per_texel())
                    as u64;
                let tight_span = (u64::from(tex.height.saturating_sub(1)))
                    .saturating_mul(u64::from(tex.row_bytes))
                    .saturating_add(u64::from(tex.width).saturating_mul(desc_bpp));
                let candidate = tex.height > 0
                    && (mixed_injects
                        || standing.iter().any(|&index| {
                        let surface = live[index].surface;
                        let bpp = crate::gpu_state::gxm_color_bytes_per_pixel(surface.format)
                            .unwrap_or(4) as u64;
                        let pitch =
                            u64::from(surface.stride_px.max(surface.width)).saturating_mul(bpp);
                        ranges_overlap(
                            tex.data_addr,
                            tight_span,
                            surface.addr,
                            surface_bytes(
                                surface.stride_px,
                                surface.width,
                                surface.height,
                                surface.format,
                            )
                            .saturating_add(pitch),
                        )
                        }));
                // Judge the overlay on geometry alone first:
                // materialising a surface the descriptor's
                // tight rows never touch, or one whose bytes
                // the overlay then refuses, pays a chain drain
                // and a full readback for nothing.
                let overlay = if candidate
                    && (!plane_shaped || at_live_base)
                    && (mixed_injects || exact_overlay_sample(tex, &standing_surfaces))
                {
                    let touching: Vec<TargetSurface> = standing
                        .iter()
                        .map(|&index| live[index].surface)
                        .filter(|surface| surface_tight_intersects_descriptor(tex, surface))
                        .collect();
                    if standing.iter().any(|&index| {
                        surface_tight_intersects_descriptor(tex, &live[index].surface)
                            && live[index].cpu.is_none()
                            && live[index].gpu.is_some()
                    }) {
                        note_materialisation(
                            "live",
                            tex,
                            claiming.map_or(tex.data_addr, |index| live[index].surface.addr),
                            &touching,
                            support,
                        );
                    }
                    let needed: Vec<usize> = standing
                        .iter()
                        .copied()
                        .filter(|&index| {
                            surface_tight_intersects_descriptor(tex, &live[index].surface)
                                && live[index].cpu.is_none()
                                && live[index].gpu.is_some()
                        })
                        .collect();
                    if !needed.is_empty() {
                        claimed.split.mat_live += needed.len() as u64;
                        let colours: Vec<ColourRef> = needed
                            .iter()
                            .map(|&index| live[index].gpu.expect("filtered above"))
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
                    if mixed_injects {
                        // Cross only the tight ranges
                        // this plan injects from each
                        // writer, less what an earlier
                        // binding already crossed; a
                        // writer no retained surface
                        // answers leaves the
                        // reconstruction unspelled and
                        // the refusal below names it.
                        let plan = mixed.as_ref().expect("mixed_injects judged");
                        let mut writers: Vec<PlaneWriter> = Vec::new();
                        for injection in &plan.injections {
                            if !writers.contains(&injection.writer) {
                                writers.push(injection.writer);
                            }
                        }
                        for writer in writers {
                            let wanted: Vec<PlaneRange> = plan
                                .injections
                                .iter()
                                .filter(|injection| injection.writer == writer)
                                .flat_map(|injection| {
                                    injection.segments.iter().map(move |&(_, src, len)| {
                                        PlaneRange {
                                            stencil: injection.stencil,
                                            offset: src,
                                            len,
                                        }
                                    })
                                })
                                .collect();
                            let missing = match plane_cache.iter().find(|(held, _)| *held == writer)
                            {
                                Some((_, held)) => held.missing_ranges(&wanted),
                                None => coalesce_plane_ranges(&wanted),
                            };
                            if missing.is_empty() {
                                continue;
                            }
                            claimed.split.mat_plane += 1;
                            let Some(crossed) = plane_bytes(&PlaneRequest {
                                writer: &writer,
                                ranges: &missing,
                            })?
                            else {
                                continue;
                            };
                            match plane_cache.iter_mut().find(|(held, _)| *held == writer) {
                                Some((_, held)) => {
                                    held.segments.extend(crossed.segments);
                                    held.copied_bytes += crossed.copied_bytes;
                                }
                                None => plane_cache.push((writer, crossed)),
                            }
                        }
                        let recon_started = std::time::Instant::now();
                        let bytes =
                            mixed_overlay_sample_bytes(tex, &surfaces, plan, &plane_cache);
                        claimed.split.recon += recon_started.elapsed();
                        bytes
                    } else {
                        let recon_started = std::time::Instant::now();
                        let bytes = overlay_sample_bytes(tex, &surfaces);
                        claimed.split.recon += recon_started.elapsed();
                        bytes
                    }
                } else {
                    None
                };
                // Claims no standing answer spelled: a
                // plane-shaped descriptor a standing
                // surface prices away from its base, a
                // superseded colour surface, or an earlier
                // plane at its priced range. Either refuses
                // below rather than binding the guest bytes
                // the earlier render replaced, an exact
                // depth sample alone excepted. The claim
                // keeps its kind and claimer's shape for
                // the refusal's dedup key: folded into one
                // count, the three read as one refusal and
                // no log could say which surface to answer.
                // Kind and claimer by index, formatted
                // only where the refusal below is taken:
                // a retained answer may still serve this
                // binding, and the steady scan allocates
                // nothing for a claim it never names.
                enum EarlierClaim {
                    StandingPlaneShaped(usize),
                    SupersededColour(usize),
                    EarlierPlane(usize, u64),
                }
                let unanswered_claim: Option<EarlierClaim> =
                    if overlay.is_none() && !depth_exact {
                        if plane_shaped
                            && !at_live_base
                            && let Some(index) = claiming
                        {
                            Some(EarlierClaim::StandingPlaneShaped(index))
                        } else if claiming.is_none()
                            && let Some((index, _)) =
                                live.iter().enumerate().rev().find(|(_, slot)| {
                                    !slot.standing
                                        && overlaps(tex.data_addr, range, &slot.surface)
                                })
                        {
                            Some(EarlierClaim::SupersededColour(index))
                        } else {
                            earlier_planes.iter().enumerate().find_map(|(at, plane)| {
                                plane
                                    .ranges
                                    .iter()
                                    .find(|&&(addr, bytes)| {
                                        ranges_overlap(tex.data_addr, range, addr, bytes)
                                    })
                                    .map(|&(_, bytes)| EarlierClaim::EarlierPlane(at, bytes))
                            })
                        }
                    } else {
                        None
                    };
                // The bind a retained direct or conversion
                // pushes inside the match, for the memo.
                let mut final_bind: Option<SampleBind> = None;
                let mut final_claimed = depth_exact;
                let action = match overlay {
                    Some(bytes) => {
                        final_claimed = true;
                        claimed.split.cpu_distinct += 1;
                        let bytes = Texels::ready(bytes);
                        overlay_memo.insert(overlay_key(false, tex), bytes.clone());
                        Action::Cpu(bytes)
                    }
                    // A descriptor crossing an earlier plane
                    // that no mixed plan spells - unknown
                    // guest form, unretained writer, over
                    // the cap - or whose plane bytes no
                    // retained surface crossed, refuses
                    // named: leaving the guest bytes
                    // standing here would bind what the
                    // plane replaced.
                    None if (!plane_shaped || at_live_base)
                        && (mixed_injects || (plane_intersects && mixed.is_none())) =>
                    {
                        note_mixed_depth_overlap(tex, range, writers);
                        return refuse(IneligibleReason::Texture);
                    }
                    // A claimed descriptor no exact answer
                    // spells refuses named, plane-shaped at a
                    // colour base included: that address is
                    // the colour surface's, and leaving the
                    // guest bytes standing binds the zeroes
                    // the GPU never wrote there.
                    None if claiming.is_some() && (!plane_shaped || at_live_base) => {
                        let surface = live[claiming.expect("checked")].surface;
                        note_texture_refusal_keyed(
                            format!(
                                "rendered inexact delta {} tex [{}] surface [{}] overlay [{}]",
                                i64::from(tex.data_addr) - i64::from(surface.addr),
                                texture_shape_key(tex),
                                surface_shape_key(&surface),
                                standing
                                    .iter()
                                    .map(|&index| {
                                        format!("[{}]", surface_shape_key(&live[index].surface))
                                    })
                                    .collect::<Vec<_>>()
                                    .join(" ")
                            ),
                            || {
                                format!(
                                    "{} overlay [{}]",
                                    exact_target_refusal(
                                        "rendered inexact",
                                        tex,
                                        surface.addr,
                                        surface.width,
                                        surface.height,
                                        surface.stride_px,
                                        surface.format,
                                        surface.gamma,
                                    ),
                                    standing
                                        .iter()
                                        .map(|&index| {
                                            let surface = live[index].surface;
                                            format!(
                                                "[{:#x} {}x{} stride {} format {:#x} gamma {}]",
                                                surface.addr,
                                                surface.width,
                                                surface.height,
                                                surface.stride_px,
                                                surface.format,
                                                surface.gamma
                                            )
                                        })
                                        .collect::<Vec<_>>()
                                        .join(" ")
                                )
                            },
                        );
                        return refuse(IneligibleReason::Texture);
                    }
                    None if unanswered_claim.is_some() => {
                        let (kind, claimer_shape) = match unanswered_claim.expect("guard checked")
                        {
                            EarlierClaim::StandingPlaneShaped(index) => (
                                "standing-plane-shaped",
                                surface_shape_key(&live[index].surface),
                            ),
                            EarlierClaim::SupersededColour(index) => {
                                ("superseded-colour", surface_shape_key(&live[index].surface))
                            }
                            EarlierClaim::EarlierPlane(at, bytes) => {
                                let plane = &earlier_planes[at];
                                (
                                    "earlier-plane",
                                    format!(
                                        "{}x{} scale {}x{} range-bytes {}",
                                        plane.width, plane.height, plane.scale_x, plane.scale_y,
                                        bytes
                                    ),
                                )
                            }
                        };
                        note_texture_refusal_keyed(
                            format!(
                                "earlier claim inexact kind {} tex [{}] claimer [{}] standing {} live {} planes {}",
                                kind,
                                texture_shape_key(tex),
                                claimer_shape,
                                standing.len(),
                                live.len(),
                                earlier_planes.len()
                            ),
                            || {
                                // Every claimer, not only
                                // the kind the key names:
                                // a descriptor two claims
                                // cross refuses for both,
                                // and answering one alone
                                // would leave the other.
                                let standing_claim = if plane_shaped && !at_live_base {
                                    claiming.map_or_else(
                                        || "none".to_string(),
                                        |index| {
                                            let surface = live[index].surface;
                                            format!(
                                                "[{} delta {}]",
                                                surface_detail(&surface),
                                                i64::from(tex.data_addr)
                                                    - i64::from(surface.addr)
                                            )
                                        },
                                    )
                                } else {
                                    "none".to_string()
                                };
                                let superseded: Vec<String> = live
                                    .iter()
                                    .filter(|slot| {
                                        !slot.standing
                                            && overlaps(
                                                tex.data_addr,
                                                range,
                                                &slot.surface,
                                            )
                                    })
                                    .take(4)
                                    .map(|slot| {
                                        format!(
                                            "[{} delta {}]",
                                            surface_detail(&slot.surface),
                                            i64::from(tex.data_addr)
                                                - i64::from(slot.surface.addr)
                                        )
                                    })
                                    .collect();
                                let superseded_total = live
                                    .iter()
                                    .filter(|slot| {
                                        !slot.standing
                                            && overlaps(
                                                tex.data_addr,
                                                range,
                                                &slot.surface,
                                            )
                                    })
                                    .count();
                                let mut planes: Vec<String> = Vec::new();
                                let mut planes_total = 0usize;
                                for plane in earlier_planes {
                                    for &(addr, bytes) in &plane.ranges {
                                        if !ranges_overlap(
                                            tex.data_addr,
                                            range,
                                            addr,
                                            bytes,
                                        ) {
                                            continue;
                                        }
                                        planes_total += 1;
                                        if planes.len() < 4 {
                                            planes.push(format!(
                                                "[range {:#x}+{} delta {} depth {:#x} stencil {:#x} colour {:#x} {}x{} scale {}x{}]",
                                                addr,
                                                bytes,
                                                i64::from(tex.data_addr)
                                                    - i64::from(addr),
                                                plane.depth_addr,
                                                plane.stencil_addr,
                                                plane.colour_addr,
                                                plane.width,
                                                plane.height,
                                                plane.scale_x,
                                                plane.scale_y
                                            ));
                                        }
                                    }
                                }
                                format!(
                                    "earlier claim inexact kind {} tex {:#x} {}x{} format {:#x} swizzle {:#x} row {} unwritten {} standing-plane-shaped {} superseded-colour {} [{}] earlier-plane {} [{}]",
                                    kind,
                                    tex.data_addr,
                                    tex.width,
                                    tex.height,
                                    tex.base_format,
                                    tex.swizzle,
                                    tex.row_bytes,
                                    tex.guest_bytes_unwritten,
                                    standing_claim,
                                    superseded_total,
                                    superseded.join(" "),
                                    planes_total,
                                    planes.join(" ")
                                )
                            },
                        );
                        return refuse(IneligibleReason::Texture);
                    }
                    None if tex.guest_bytes_unwritten => {
                        // Failing a live overlay, the image an
                        // earlier frame left there answers a
                        // sample whose guest bytes nothing
                        // wrote. Retained surfaces overlay in
                        // record order, as live passes do.
                        let held = retained.sample_overlay_keys(tex.data_addr, range);
                        if held.is_empty()
                            || (plane_shaped && !held.iter().any(|key| key.0 == tex.data_addr))
                        {
                            Action::Leave
                        } else if let Some(gpu) =
                            held.iter().enumerate().rev().find_map(|(at, key)| {
                                let surface = TargetSurface {
                                    addr: key.0,
                                    width: key.1,
                                    height: key.2,
                                    stride_px: key.3,
                                    format: key.4,
                                    gamma: key.5,
                                };
                                let gpu = retained.images.get(key)?.reference(*key)?;
                                (gpu.direct_view_ready()
                                    && direct_sample(tex, &surface)
                                    && !held[at + 1..].iter().any(|later| {
                                        surface_tight_intersects_descriptor(
                                            tex,
                                            &TargetSurface {
                                                addr: later.0,
                                                width: later.1,
                                                height: later.2,
                                                stride_px: later.3,
                                                format: later.4,
                                                gamma: later.5,
                                            },
                                        )
                                    }))
                                .then_some(gpu)
                            })
                        {
                            final_bind = Some(SampleBind::Direct(gpu));
                            direct.push((
                                draw_index,
                                vertex,
                                bound.unit as u32,
                                SampleBind::Direct(gpu),
                            ));
                            Action::Direct
                        } else {
                            // As live: geometry first, and only
                            // surfaces the tight rows touch.
                            let geometries: Vec<TargetSurface> = held
                                .iter()
                                .map(|key| TargetSurface {
                                    addr: key.0,
                                    width: key.1,
                                    height: key.2,
                                    stride_px: key.3,
                                    format: key.4,
                                    gamma: key.5,
                                })
                                .collect();
                            // As live, a conversion answers
                            // before any byte materialises.
                            let gpus: Vec<Option<ColourRef>> = held
                                .iter()
                                .map(|key| {
                                    retained
                                        .images
                                        .get(key)
                                        .and_then(|entry| entry.reference(*key))
                                })
                                .collect();
                            if let Some(convert) = convert_bind(
                                tex,
                                &geometries,
                                &gpus,
                                Some(held.len() - 1),
                                support,
                                convert_ready,
                                decode_ready,
                                encode_ready,
                            ) {
                                let bind = SampleBind::Convert(convert);
                                convert_memo.insert(overlay_key(true, tex), bind.clone());
                                final_bind = Some(bind.clone());
                                direct.push((draw_index, vertex, bound.unit as u32, bind));
                                Action::Direct
                            } else {
                                if exact_overlay_sample(tex, &geometries) {
                                    let touching: Vec<TargetSurface> = geometries
                                        .iter()
                                        .copied()
                                        .filter(|surface| {
                                            surface_tight_intersects_descriptor(tex, surface)
                                        })
                                        .collect();
                                    if held.iter().zip(&geometries).any(|(key, surface)| {
                                        surface_tight_intersects_descriptor(tex, surface)
                                            && retained.images[key].cpu.is_none()
                                            && retained.images[key].gpu.is_some()
                                    }) {
                                        note_materialisation(
                                            "retained",
                                            tex,
                                            held.last().map_or(tex.data_addr, |key| key.0),
                                            &touching,
                                            support,
                                        );
                                    }
                                    let needed: Vec<RetainedKey> = held
                                        .iter()
                                        .zip(&geometries)
                                        .filter(|(key, surface)| {
                                            surface_tight_intersects_descriptor(tex, surface)
                                                && retained.images[key].cpu.is_none()
                                                && retained.images[key]
                                                    .reference(**key)
                                                    .is_some()
                                        })
                                        .map(|(key, _)| *key)
                                        .collect();
                                    if !needed.is_empty() {
                                        claimed.split.mat_retained += needed.len() as u64;
                                        let colours: Vec<ColourRef> = needed
                                            .iter()
                                            .map(|key| {
                                                retained.images[key]
                                                    .reference(*key)
                                                    .expect("filtered above")
                                            })
                                            .collect();
                                        for (key, bytes) in
                                            needed.iter().zip(materialize(&colours)?)
                                        {
                                            retained
                                                .images
                                                .get_mut(key)
                                                .expect("key listed")
                                                .cpu = Some(bytes);
                                        }
                                    }
                                }
                                let surfaces: Vec<(TargetSurface, &[u8])> = held
                                    .iter()
                                    .map(|key| {
                                        (
                                            TargetSurface {
                                                addr: key.0,
                                                width: key.1,
                                                height: key.2,
                                                stride_px: key.3,
                                                format: key.4,
                                                gamma: key.5,
                                            },
                                            retained.images[key].cpu.as_deref().unwrap_or(&[]),
                                        )
                                    })
                                    .collect();
                                let recon_started = std::time::Instant::now();
                                let reconstructed = overlay_sample_bytes(tex, &surfaces);
                                claimed.split.recon += recon_started.elapsed();
                                match reconstructed {
                                    Some(bytes) => {
                                        claimed.split.cpu_distinct += 1;
                                        let bytes = Texels::ready(bytes);
                                        overlay_memo.insert(overlay_key(true, tex), bytes.clone());
                                        Action::Cpu(bytes)
                                    }
                                    None if plane_shaped
                                        && !held.iter().any(|key| key.0 == tex.data_addr) =>
                                    {
                                        Action::Leave
                                    }
                                    None => {
                                        let key = held.last().expect("held checked");
                                        note_texture_refusal_keyed(
                                            format!(
                                                "retained inexact delta {} tex [{}] surface [{}x{} stride {} format {:#x} gamma {}]",
                                                i64::from(tex.data_addr) - i64::from(key.0),
                                                texture_shape_key(tex),
                                                key.1,
                                                key.2,
                                                key.3,
                                                key.4,
                                                key.5
                                            ),
                                            || {
                                                exact_target_refusal(
                                                    "retained inexact",
                                                    tex,
                                                    key.0,
                                                    key.1,
                                                    key.2,
                                                    key.3,
                                                    key.4,
                                                    key.5,
                                                )
                                            },
                                        );
                                        return refuse(IneligibleReason::Texture);
                                    }
                                }
                            }
                        }
                    }
                    None => Action::Leave,
                };
                count_claimed!(final_claimed, true);
                action_memo.insert(
                    action_key,
                    match &action {
                        Action::Direct => MemoAction::Direct(
                            final_bind.expect("a direct verdict pushed its bind"),
                            final_claimed,
                        ),
                        Action::Cpu(bytes) => {
                            MemoAction::Cpu(bytes.clone(), final_claimed)
                        }
                        Action::Leave => MemoAction::Leave(final_claimed),
                    },
                );
                if matches!(action, Action::Cpu(_)) {
                    clone_needed = true;
                    direct.push((draw_index, vertex, bound.unit as u32, SampleBind::Earlier));
                }
                actions.push((draw_index, vertex, binding_index, action));
            }
        }
        if let Some(target) = scene.target.as_ref() {
            drawn.push_draw(draw, target.width, target.height);
        }
    }
    // A memory window naming an earlier pass's surface
    // reads bytes that pass rendered on the GPU, not the
    // captured guest bytes. Where every surface it meets
    // stands on the GPU in the identity byte layout -
    // raw64 and the four-byte formats at selector zero -
    // its tight rows copy into the packed window block in
    // this scene's command buffer, in pass order, and no
    // fence, readback or clone stands between the passes.
    // A standing raw64 window no copy spells whole keeps
    // the CPU fill below; a window over any other earlier
    // colour surface, standing or superseded, or over an
    // earlier plane at the ranges its guest format and
    // stride spell, refuses whole rather than binding
    // stale bytes. Judged after the bindings, as the
    // shape preflight judged them, so a texture refusal
    // keeps its name.
    let mut window_fills: WindowFills = Vec::new();
    // One verdict a captured allocation: the same window
    // bound by two draws under spellings only one of
    // which a copy can align fills by the weaker verdict
    // whole, never half on the GPU and half stale.
    let mut window_verdicts: Vec<(usize, u32, bool)> = Vec::new();
    for draw in scene
        .draws
        .iter()
        .filter(|draw| draw_rasterises(scene, draw))
        .filter_map(|draw| draw.gxp.as_ref())
    {
      for set in [&draw.mem_windows, &draw.frag_mem_windows] {
        // A per-draw span places its windows by guest
        // address: a set naming a window off the word
        // grid cannot promise a copy's destination
        // alignment, so its windows keep the old verdict.
        let set_aligned = set.iter().all(|window| window.0 % 4 == 0);
        for window in set {
        let depth_overlap = earlier_planes.iter().any(|plane| {
            plane
                .ranges
                .iter()
                .any(|&(addr, bytes)| window_overlaps(window, addr, bytes))
        });
        let touching: Vec<usize> = live
            .iter()
            .enumerate()
            .filter(|(_, slot)| overlaps(window.0, window.1.len() as u64, &slot.surface))
            .map(|(index, _)| index)
            .collect();
        let gpu_fill = if depth_overlap || touching.is_empty() || !set_aligned {
            None
        } else {
            let mut copies = Vec::new();
            let mut spelled = true;
            for &index in &touching {
                let slot = &live[index];
                match (slot.standing, slot.gpu) {
                    (true, Some(source)) => {
                        match window_fill_copies(window, &slot.surface, source) {
                            Some(mut part) => copies.append(&mut part),
                            None => spelled = false,
                        }
                    }
                    _ => spelled = false,
                }
                if !spelled {
                    break;
                }
            }
            spelled.then_some(copies)
        };
        let key = (Arc::as_ptr(&window.1) as *const u8 as usize, window.0);
        let held = window_verdicts
            .iter()
            .find(|held| held.0 == key.0 && held.1 == key.1)
            .map(|held| held.2);
        if let Some(copies) = gpu_fill.filter(|_| held != Some(false)) {
            if held.is_none() {
                window_verdicts.push((key.0, key.1, true));
                claimed.split.window_fills += 1;
                window_fills.push(WindowFill {
                    captured: window.1.clone(),
                    addr: window.0,
                    copies,
                });
            }
            continue;
        }
        if held == Some(true) {
            // A later spelling of a GPU-filled window no
            // copy aligns: the fill leaves whole and the
            // old verdict below answers every spelling.
            window_verdicts
                .iter_mut()
                .find(|held| held.0 == key.0 && held.1 == key.1)
                .expect("held checked")
                .2 = false;
            claimed.split.window_fills -= 1;
            window_fills.retain(|fill| {
                !(Arc::ptr_eq(&fill.captured, &window.1) && fill.addr == window.0)
            });
        } else if held.is_none() && !touching.is_empty() {
            window_verdicts.push((key.0, key.1, false));
        }
        let colour_overlap = touching.iter().any(|&index| {
            !vitars_platform::gpu::raw64_color_format(live[index].surface.format)
        });
        if !depth_overlap
            && !colour_overlap
            && touching.iter().any(|&index| live[index].standing)
        {
            // The raw64 CPU fill below, in the clone it
            // forces.
            clone_needed = true;
        }
        if depth_overlap || colour_overlap {
            let class = if depth_overlap { "depth" } else { "colour" };
            // Both claim families count into the key: a
            // window crossing a plane and a colour
            // surface refuses for both, and the class
            // alone named only the first.
            let depth_claims = earlier_planes
                .iter()
                .flat_map(|plane| plane.ranges.iter())
                .filter(|&&(addr, bytes)| window_overlaps(window, addr, bytes))
                .count();
            let colour_claims = live
                .iter()
                .filter(|slot| {
                    !vitars_platform::gpu::raw64_color_format(slot.surface.format)
                        && overlaps(window.0, window.1.len() as u64, &slot.surface)
                })
                .count();
            note_refusal_keyed(
                IneligibleReason::MemoryWindow,
                format!(
                    "chain window overlaps earlier {class} surface len {} depth-claims {} colour-claims {}",
                    window.1.len(),
                    depth_claims,
                    colour_claims
                ),
                || {
                    let mut planes: Vec<String> = Vec::new();
                    for plane in earlier_planes {
                        for &(addr, bytes) in &plane.ranges {
                            if window_overlaps(window, addr, bytes) && planes.len() < 4 {
                                planes.push(format!(
                                    "[range {:#x}+{} delta {} depth {:#x} stencil {:#x} colour {:#x} {}x{} scale {}x{}]",
                                    addr,
                                    bytes,
                                    i64::from(window.0) - i64::from(addr),
                                    plane.depth_addr,
                                    plane.stencil_addr,
                                    plane.colour_addr,
                                    plane.width,
                                    plane.height,
                                    plane.scale_x,
                                    plane.scale_y
                                ));
                            }
                        }
                    }
                    let colour: Vec<String> = live
                        .iter()
                        .filter(|slot| {
                            !vitars_platform::gpu::raw64_color_format(slot.surface.format)
                                && overlaps(
                                    window.0,
                                    window.1.len() as u64,
                                    &slot.surface,
                                )
                        })
                        .take(4)
                        .map(|slot| {
                            format!(
                                "[{} standing {} delta {}]",
                                surface_detail(&slot.surface),
                                slot.standing,
                                i64::from(window.0) - i64::from(slot.surface.addr)
                            )
                        })
                        .collect();
                    format!(
                        "chain window {:#x}+{} overlaps earlier {} surface depth-claims {} [{}] colour-claims {} [{}]",
                        window.0,
                        window.1.len(),
                        class,
                        depth_claims,
                        planes.join(" "),
                        colour_claims,
                        colour.join(" ")
                    )
                },
            );
            return refuse(IneligibleReason::MemoryWindow);
        }
        }
      }
    }
    if !clone_needed {
        return Ok((std::borrow::Cow::Borrowed(scene), direct, window_fills, claimed));
    }
    // The clone the CPU actions force, timed in segments
    // around the window materialisations inside it: their
    // fence wait is the caller's mat-wait, and counting
    // it here too would double it in the split.
    claimed.split.clone_draws += scene.draws.len() as u64;
    let mut clone_started = std::time::Instant::now();
    let action_index: std::collections::HashMap<(usize, bool, usize), &Action> = actions
        .iter()
        .map(|(draw_at, vertex_at, binding_at, action)| {
            ((*draw_at, *vertex_at, *binding_at), action)
        })
        .collect();
    let extent = raster_extent(scene);
    let mut scene = scene.clone();
    for (draw_index, draw) in scene.draws.iter_mut().enumerate() {
        let rasterises = match extent {
            Some((width, height)) => draw_rasterises_in(draw, width, height),
            None => {
                draw_is_effective(draw)
                    && draw.region_clip.mode & 0xC000_0000
                        != vitars_platform::gpu::RegionClip::ALL
            }
        };
        if !rasterises {
            continue;
        }
        let Some(gxp) = draw.gxp.as_mut() else {
            continue;
        };
        // Memory windows over an earlier raw64 target take
        // that target's bytes, in pass order so the latest
        // live pass wins; a window over any other earlier
        // surface refused above.
        for window in gxp
            .mem_windows
            .iter_mut()
            .chain(gxp.frag_mem_windows.iter_mut())
        {
            // A GPU-filled window's bytes land in its
            // packed block at recording; filling the
            // captured copy too would pay the fence the
            // fill exists to remove.
            if window_fills.iter().any(|fill| {
                Arc::ptr_eq(&fill.captured, &window.1) && fill.addr == window.0
            }) {
                continue;
            }
            for &index in &standing {
                let surface = live[index].surface;
                if !vitars_platform::gpu::raw64_color_format(surface.format)
                    || !overlaps(window.0, window.1.len() as u64, &surface)
                {
                    continue;
                }
                if live[index].cpu.is_none()
                    && let Some(gpu) = live[index].gpu
                {
                    let offset = i64::from(window.0) - i64::from(surface.addr);
                    note_once_keyed(
                        format!(
                            "materialisation window len {} offset {} support shader {} byte {} raw-seed {} surface [{} kind {:?}]",
                            window.1.len(),
                            offset,
                            support.shader,
                            support.byte,
                            support.raw_seed,
                            surface_shape_key(&surface),
                            surface_kind(&surface)
                        ),
                        || {
                            format!(
                                "materialisation window {:#x}+{} offset {} support shader {} byte {} raw-seed {} surface [{:#x} {}x{} stride {} format {:#x} gamma {} kind {:?}]",
                                window.0,
                                window.1.len(),
                                offset,
                                support.shader,
                                support.byte,
                                support.raw_seed,
                                surface.addr,
                                surface.width,
                                surface.height,
                                surface.stride_px,
                                surface.format,
                                surface.gamma,
                                surface_kind(&surface)
                            )
                        },
                    );
                    claimed.split.mat_window += 1;
                    claimed.split.clone += clone_started.elapsed();
                    let materialised = materialize(&[gpu]).map(|mut bytes| bytes.remove(0));
                    clone_started = std::time::Instant::now();
                    live[index].cpu = Some(materialised?);
                }
                if let Some(cpu) = &live[index].cpu {
                    fill_window_from_raw(
                        window,
                        surface.addr,
                        surface.width,
                        surface.height,
                        surface.stride_px,
                        cpu,
                    );
                }
            }
        }
        for (vertex, bound_textures) in [
            (false, Arc::make_mut(&mut gxp.textures)),
            (true, Arc::make_mut(&mut gxp.vertex_textures)),
        ] {
            for (binding_index, bound) in bound_textures.iter_mut().enumerate() {
                let Some(action) = action_index.get(&(draw_index, vertex, binding_index)) else {
                    continue;
                };
                match action {
                    Action::Direct => {
                        bound.tex.guest_bytes_unwritten = false;
                    }
                    Action::Cpu(bytes) => {
                        let tex = &mut bound.tex;
                        tex.rgba = bytes.clone();
                        tex.guest_bytes_unwritten = false;
                        // A float descriptor's reconstruction
                        // is half texels: the seam spells
                        // them, and gamma, a byte spelling,
                        // no longer darkens the lanes.
                        if descriptor_is_wide(tex.base_format) {
                            tex.texel = TexelSeam::Rgba16Float;
                            tex.gamma = false;
                        }
                        tex.row_bytes = tex.width * tex.texel.bytes_per_texel() as u32;
                        // The payloads name the guest bytes
                        // this image replaces; left standing,
                        // an expansion downstream would read
                        // the stale bytes instead.
                        tex.compressed = None;
                        tex.raw = None;
                        tex.planar_yuv = None;
                    }
                    Action::Leave => {}
                }
            }
        }
    }
    claimed.split.clone += clone_started.elapsed();
    Ok((std::borrow::Cow::Owned(scene), direct, window_fills, claimed))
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
