//! Scene planning: the spares planning recycles -
//! the plan buffers a submitted scene hands back, the
//! arena reservations and family accounting, the
//! geometry and window dedup keys, and the linked
//! attribute spellings a packed row names. Recorded
//! split of `scene.rs` beside `scene_plan` (the
//! restructure's planned-types slice,
//! `docs/vulkan-restructure.md`, gate 3); the old
//! renderer calls everything here through its
//! imports, so what pools, what reserves and what a
//! key compares are exactly what they were before
//! the move.

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;
use vitars_platform::gpu::GxpAttr;
use vitars_shader::module::MemWindow;

use super::descriptor_plan::Binding;
use super::descriptors::{recycle, recycle_map};
use super::frame::UploadRing;
use super::pipeline_key::{PipelineKey, VertexLayoutAttr};
use super::refusal::IneligibleReason;
use super::scene_gates::{PlanResult, refuse_err};
use super::scene_plan::{DepthBlockKey, PlannedDraw, PlannedTextureBind};
use super::scene_plan_scene::{PlannedScene, StagingWrite};
use super::scene_plan_texture::{PlannedTexture, SamplerKey, TextureDedup};

/// Per-draw plan buffers kept for reuse: a pipeline-cache
/// hit frees the key's three lists and the draw's guest and
/// layout lists, so the next draw refills the same
/// allocations instead of allocating its own. Contents are
/// cleared on return; capacity alone carries over.
#[derive(Default)]
pub(crate) struct PlanSpares {
    pub(crate) vertex_layout: Vec<VertexLayoutAttr>,
    pub(crate) sampler_units: Vec<u8>,
    pub(crate) vertex_sampler_units: Vec<u8>,
    pub(crate) guest_attrs: Vec<GuestAttr>,
    pub(crate) packed: Vec<PackedAttr>,
    pub(crate) layout_key: LayoutKey,
    /// Scene-level plan buffers: the arena and staging
    /// byte lists, the draw and texture lists and the
    /// geometry dedup map, returned after submission so
    /// the next scene refills the same allocations
    /// instead of allocating its own each scene.
    pub(crate) arena: Vec<u8>,
    pub(crate) staging: Vec<u8>,
    pub(crate) staging_writes: Vec<StagingWrite>,
    pub(crate) draws: Vec<PlannedDraw>,
    pub(crate) textures: Vec<PlannedTexture>,
    pub(crate) geometry: vitars_platform::fasthash::FxHashMap<(usize, usize), (Arc<[u8]>, u64)>,
    /// The scene dynamic-geometry dedup maps, returned
    /// cleared with the geometry map.
    pub(crate) dynamic_packed: vitars_platform::fasthash::FxHashMap<RepackKey, (Arc<[u8]>, u64)>,
    pub(crate) dynamic_clamped:
        vitars_platform::fasthash::FxHashMap<ClampKey, (Arc<[u8]>, u64, bool)>,
    /// The scene SA-bank arena dedup map, returned cleared
    /// with the geometry map.
    pub(crate) sa_banks: vitars_platform::fasthash::FxHashMap<(usize, usize), (Arc<[u8]>, u64)>,
    /// The scene window and depth dedup maps, returned
    /// cleared with the geometry map; the window bucket
    /// lists pool beside their map.
    pub(crate) window_blocks: vitars_platform::fasthash::FxHashMap<u64, Vec<WindowPlacement>>,
    pub(crate) window_buckets: Vec<Vec<WindowPlacement>>,
    pub(crate) depth_blocks: HashMap<DepthBlockKey, u64>,
    /// The scene depth-block memo list, returned
    /// cleared with the depth map.
    pub(crate) depth_memo: Vec<(u64, [u32; 16], u64)>,
    /// The scene sampler memo list, returned cleared
    /// with the depth memo.
    pub(crate) sampler_memo: Vec<(SamplerKey, usize)>,
    /// The planned draws' own binding lists, pooled:
    /// a draw spells its uniforms, textures and self
    /// refills into lists a submitted scene hands back
    /// cleared here, so the next scene's draws refill
    /// the same allocations instead of allocating a
    /// list a draw. The pools hold at most the draws
    /// of the largest chain planned before its scenes
    /// were absorbed, as the draw spare holds its
    /// largest scene.
    pub(crate) uniform_lists: Vec<Vec<Binding>>,
    pub(crate) texture_lists: Vec<Vec<PlannedTextureBind>>,
    pub(crate) refill_lists: Vec<Vec<usize>>,
    /// The scene texture dedup indexes, returned cleared
    /// after planning so their maps refill instead of
    /// reallocating a scene.
    pub(crate) dedup: TextureDedup,
}

impl PlanSpares {
    /// Take the scene texture dedup indexes out for
    /// one scene's planning, leaving the slot empty.
    /// The slot stands cleared by [`Self::return_dedup`]
    /// or default after a refused scene dropped its
    /// indexes, so the take spells no clear of its own.
    pub(crate) fn take_dedup(&mut self) -> TextureDedup {
        std::mem::take(&mut self.dedup)
    }

    /// Return a planned scene's dedup indexes cleared
    /// into their empty slot, keeping the map
    /// allocations for the next scene.
    pub(crate) fn return_dedup(&mut self, mut dedup: TextureDedup) {
        dedup.clear();
        self.dedup = dedup;
    }

    /// Take back a key the pipeline cache did not keep,
    /// cleared for the next draw.
    pub(crate) fn absorb_key(&mut self, key: PipelineKey) {
        let PipelineKey {
            vertex_layout,
            sampler_units,
            vertex_sampler_units,
            ..
        } = key;
        recycle(&mut self.vertex_layout, vertex_layout);
        recycle(&mut self.sampler_units, sampler_units);
        recycle(&mut self.vertex_sampler_units, vertex_sampler_units);
    }

    /// Take back a submitted scene's plan buffers,
    /// cleared for the next scene. The larger allocation
    /// stands where a spare already holds one, so a
    /// small scene never shrinks the next large one.
    pub(crate) fn absorb_scene(&mut self, planned: &mut PlannedScene) {
        recycle(&mut self.arena, std::mem::take(&mut planned.arena));
        recycle(&mut self.staging, std::mem::take(&mut planned.staging));
        planned.staging_len = 0;
        recycle(
            &mut self.staging_writes,
            std::mem::take(&mut planned.staging_writes),
        );
        // The draws' own binding lists pool beside the
        // lists the scene never spent, cleared: the
        // next scene's draws refill them instead of
        // allocating a uniforms list a draw and a
        // textures list a textured draw, which clearing
        // the draw spare freed whole. A list that never
        // allocated has nothing to pool.
        self.uniform_lists.append(&mut planned.uniform_lists);
        self.texture_lists.append(&mut planned.texture_lists);
        self.refill_lists.append(&mut planned.refill_lists);
        let mut draws = std::mem::take(&mut planned.draws);
        for draw in &mut draws {
            let mut uniforms = std::mem::take(&mut draw.uniforms);
            if uniforms.capacity() > 0 {
                uniforms.clear();
                self.uniform_lists.push(uniforms);
            }
            let mut textures = std::mem::take(&mut draw.textures);
            if textures.capacity() > 0 {
                textures.clear();
                self.texture_lists.push(textures);
            }
            let mut refills = std::mem::take(&mut draw.self_refills);
            if refills.capacity() > 0 {
                refills.clear();
                self.refill_lists.push(refills);
            }
        }
        recycle(&mut self.draws, draws);
        recycle(&mut self.textures, std::mem::take(&mut planned.textures));
        recycle_map(&mut self.geometry, std::mem::take(&mut planned.geometry));
        recycle_map(
            &mut self.dynamic_packed,
            std::mem::take(&mut planned.dynamic_packed),
        );
        recycle_map(
            &mut self.dynamic_clamped,
            std::mem::take(&mut planned.dynamic_clamped),
        );
        recycle_map(&mut self.sa_banks, std::mem::take(&mut planned.sa_banks));
        let mut window_blocks = std::mem::take(&mut planned.window_blocks);
        for (_, mut bucket) in window_blocks.drain() {
            bucket.clear();
            self.window_buckets.push(bucket);
        }
        recycle_map(&mut self.window_blocks, window_blocks);
        let mut window_buckets = std::mem::take(&mut planned.window_buckets);
        self.window_buckets.append(&mut window_buckets);
        recycle_map(
            &mut self.depth_blocks,
            std::mem::take(&mut planned.depth_blocks),
        );
        recycle(
            &mut self.depth_memo,
            std::mem::take(&mut planned.depth_memo),
        );
        recycle(
            &mut self.sampler_memo,
            std::mem::take(&mut planned.sampler_memo),
        );
    }
}

/// The arena's reservation cap: past it a scene
/// refuses whole by name instead of growing the
/// host allocation without bound.
const ARENA_CAP: u64 = 512 * 1024 * 1024;

/// Which family one arena placement belongs to, for the
/// chain line's arena split.
#[derive(Clone, Copy)]
pub(crate) enum ArenaFamily {
    Geometry,
    Sa,
    Window,
    Depth,
}

/// Arena bytes by family, alignment padding apart: the
/// five sum to the arena's length exact, so the chain
/// line names what the arena upload carries.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct ArenaBytes {
    pub(crate) geometry: u64,
    pub(crate) sa: u64,
    pub(crate) window: u64,
    pub(crate) depth: u64,
    pub(crate) pad: u64,
}

impl ArenaBytes {
    pub(crate) fn total(self) -> u64 {
        self.geometry + self.sa + self.window + self.depth + self.pad
    }

    pub(crate) fn add(&mut self, family: ArenaFamily, bytes: u64) {
        match family {
            ArenaFamily::Geometry => self.geometry += bytes,
            ArenaFamily::Sa => self.sa += bytes,
            ArenaFamily::Window => self.window += bytes,
            ArenaFamily::Depth => self.depth += bytes,
        }
    }
}

impl std::ops::AddAssign for ArenaBytes {
    fn add_assign(&mut self, other: Self) {
        self.geometry += other.geometry;
        self.sa += other.sa;
        self.window += other.window;
        self.depth += other.depth;
        self.pad += other.pad;
    }
}

/// Reserve `len` zeroed bytes in an arena at `align`,
/// returning the offset: uniform blocks written in place
/// instead of through a temporary vector a draw. The
/// zeroing is load-bearing where the writer leaves gaps
/// or a tail unwritten - a window block's header lanes, an
/// SA bank shorter than its block, the zero vertex after
/// repacked geometry - so those reservations keep it.
pub(crate) fn arena_reserve(arena: &mut Vec<u8>, len: usize, align: usize) -> PlanResult<u64> {
    let (offset, end) = UploadRing::place(arena.len() as u64, len as u64, align as u64, ARENA_CAP)
        .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
    arena.resize(end as usize, 0);
    Ok(offset)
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
pub(crate) unsafe fn arena_reserve_filled(
    arena: &mut Vec<u8>,
    len: usize,
    align: usize,
    fill: impl FnOnce(&mut [u8]),
) -> PlanResult<u64> {
    let (offset, end) = UploadRing::place(arena.len() as u64, len as u64, align as u64, ARENA_CAP)
        .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
    let (offset, end) = (offset as usize, end as usize);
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

/// Captured window bytes one draw carries, both
/// stages: what its packed window blocks will place
/// in the arena, before dedup shares any of them.
pub(crate) fn arena_window_bytes(
    vert_windows: &[(u32, Arc<[u8]>)],
    frag_windows: &[(u32, Arc<[u8]>)],
) -> usize {
    vert_windows
        .iter()
        .chain(frag_windows.iter())
        .fold(0usize, |sum, window| sum.saturating_add(window.1.len()))
}

/// Arena reserve from the draws' uniform estimate:
/// both SA banks, the 28-word depth block, four
/// alignment paddings and the captured window bytes
/// a draw, summed saturating over the shader draws
/// as `(vert_sa, frag_sa, windows)` byte counts.
/// Resident geometry bypasses the arena, so the old
/// geometry-sized reserve allocated its 256 KB cap a
/// scene for an arena a tenth that size; geometry
/// still on the arena path grows it by doubling. An
/// estimate short of the placements costs a regrow
/// mid-plan, never a wrong byte: every placement
/// reserves exact through [`PlannedScene::arena_reserve`].
pub(crate) fn arena_reserve_estimate(
    draws: impl IntoIterator<Item = (usize, usize, usize)>,
    uniform_align: usize,
) -> usize {
    draws
        .into_iter()
        .fold(0usize, |total, (vert_sa, frag_sa, windows)| {
            total
                .saturating_add(vert_sa)
                .saturating_add(frag_sa)
                .saturating_add(28 * 4)
                .saturating_add(4 * uniform_align)
                .saturating_add(windows)
        })
}

/// What one repack is a function of besides the source
/// allocation and stride, per linked attribute.
/// One attribute's geometry-cache spelling: guest offset,
/// guest format, guest components, surplus fill bits and
/// the packed format the row fetches it with. The packed
/// format stands in the key because the packed bytes are
/// its function: a device that cannot fetch a format
/// repacks the lane, and its bytes must never answer a
/// draw planned native, or the reverse.
pub(crate) type LayoutKey = Vec<(u32, u8, u8, [u32; 4], u32)>;

/// The layout list's Fx hash, spelled once where the
/// list is built and carried beside it: a draw state
/// holds its layout across scenes, so the hash is
/// priced once a state instead of once a probe, and
/// every geometry map the key enters hashes four
/// integers rather than the list whole. Equality
/// still compares the list, so a hash collision can
/// only share a bucket, never a blob.
pub(crate) fn layout_hash(layout: &[(u32, u8, u8, [u32; 4], u32)]) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut hasher = vitars_platform::fasthash::FxHasher::default();
    layout.hash(&mut hasher);
    hasher.finish()
}

/// What one repack is a function of besides the source
/// allocation itself: guest stride and, per linked
/// attribute, guest offset, format, component count and
/// surplus fill bits.
#[derive(PartialEq, Eq, Clone)]
pub(crate) struct RepackKey {
    source: usize,
    len: usize,
    stride: u32,
    /// [`layout_hash`] of `layout`, carried so hashing
    /// the key never re-walks the list. Derived from
    /// the list at every construction, so equal keys
    /// always carry equal hashes.
    layout_hash: u64,
    pub(crate) layout: LayoutKey,
}

impl std::hash::Hash for RepackKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_usize(self.source);
        state.write_usize(self.len);
        state.write_u32(self.stride);
        state.write_u64(self.layout_hash);
    }
}

impl RepackKey {
    /// The key pricing its layout list itself, for
    /// callers holding no carried hash.
    #[cfg(test)]
    pub(crate) fn new(source: &Arc<[u8]>, stride: u32, layout: LayoutKey) -> Self {
        let hash = layout_hash(&layout);
        Self::with_hash(source, stride, layout, hash)
    }

    /// The key under a layout hash its caller already
    /// holds, spelled where the layout was built.
    pub(crate) fn with_hash(
        source: &Arc<[u8]>,
        stride: u32,
        layout: LayoutKey,
        layout_hash: u64,
    ) -> Self {
        Self {
            source: source.as_ptr() as usize,
            len: source.len(),
            stride,
            layout_hash,
            layout,
        }
    }
}

/// What one index clamp is a function of besides the source
/// allocation: element width and the vertex count indices
/// clamp against.
#[derive(PartialEq, Eq, Hash, Clone, Copy)]
pub(crate) struct ClampKey {
    source: usize,
    len: usize,
    index_u32: bool,
    vertex_count: usize,
}

impl ClampKey {
    pub(crate) fn new(source: &Arc<[u8]>, index_u32: bool, vertex_count: usize) -> Self {
        Self {
            source: source.as_ptr() as usize,
            len: source.len(),
            index_u32,
            vertex_count,
        }
    }
}

/// One packed window block already placed in a scene
/// arena: everything the packed bytes are a function of
/// besides the arena itself. The captured allocations
/// are held, so their identities cannot recycle while
/// the scene plans; content is never compared.
pub(crate) struct WindowPlacement {
    pub(crate) spec: Vec<MemWindow>,
    pub(crate) captured: Vec<(u32, Arc<[u8]>)>,
    pub(crate) extents: Option<Vec<u32>>,
    pub(crate) align: usize,
    pub(crate) offset: u64,
}

impl WindowPlacement {
    /// Whether a draw's window set packs to this block:
    /// same spec, same captured allocations at the same
    /// guest addresses, same per-draw extents and the
    /// same placement alignment.
    pub(crate) fn matches(
        &self,
        spec: &[MemWindow],
        captured: &[(u32, Arc<[u8]>)],
        extents: Option<&[u32]>,
        align: usize,
    ) -> bool {
        self.align == align
            && self.spec == spec
            && self.extents.as_deref() == extents
            && self.captured.len() == captured.len()
            && self
                .captured
                .iter()
                .zip(captured)
                .all(|(held, new)| held.0 == new.0 && Arc::ptr_eq(&held.1, &new.1))
    }
}

/// A hash of exactly what window dedup compares, so a
/// hit allocates nothing and a collision only compares.
/// Fx-hashed, as the map it buckets is: the fields are
/// plain integers spelled once a window binding, and
/// the exact compare still decides a collision.
pub(crate) fn window_block_hash(
    spec: &[MemWindow],
    captured: &[(u32, Arc<[u8]>)],
    extents: Option<&[u32]>,
    align: usize,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = vitars_platform::fasthash::FxHasher::default();
    align.hash(&mut hasher);
    spec.len().hash(&mut hasher);
    for window in spec {
        (
            window.buffer_index,
            window.bytes,
            window.base_sa,
            window.base_offset,
            window.per_draw,
        )
            .hash(&mut hasher);
    }
    captured.len().hash(&mut hasher);
    for (addr, bytes) in captured {
        (addr, bytes.as_ptr() as usize, bytes.len()).hash(&mut hasher);
    }
    extents.hash(&mut hasher);
    hasher.finish()
}

/// One linked attribute as planning holds it: the guest
/// binding at its base lane, the surplus fill and which
/// lanes are observed, and what the link did with the
/// guest layout - `int_fetch` and `guest_components`
/// exactly as the linked module declares them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GuestAttr {
    pub(crate) guest: Option<GxpAttr>,
    pub(crate) fill: [f32; 4],
    pub(crate) observed: [bool; 4],
    pub(crate) int_fetch: Option<bool>,
    pub(crate) guest_components: Option<u32>,
}

/// One linked attribute as the packed vertex row spells
/// it: its byte offset in the row, the format the
/// pipeline fetches it with, and the guest bytes copied
/// whole - `None` where the row carries the repacked
/// `vec4<f32>` lane instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PackedAttr {
    pub(crate) offset: u32,
    pub(crate) format: vk::Format,
    pub(crate) raw: Option<u32>,
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zeroed_reservation_pads_to_alignment() {
        let mut arena = vec![9u8; 3];
        let offset = arena_reserve(&mut arena, 4, 8).expect("reserves");
        assert_eq!(offset, 8);
        assert_eq!(&arena[..3], [9, 9, 9], "earlier bytes stand");
        assert!(
            arena[3..].iter().all(|byte| *byte == 0),
            "padding and reservation zeroed"
        );
        let offset = arena_reserve(&mut arena, 1, 1).expect("reserves");
        assert_eq!(offset, 12);
        assert_eq!(arena.len(), 13);
    }

    #[test]
    fn a_filled_reservation_pads_zero_and_lands_the_fill() {
        let mut arena = vec![9u8; 3];
        // SAFETY: the fill writes every byte it is given.
        let offset = unsafe { arena_reserve_filled(&mut arena, 4, 8, |bytes| bytes.fill(7)) }
            .expect("reserves");
        assert_eq!(offset, 8);
        assert!(arena[3..8].iter().all(|byte| *byte == 0), "padding zeroed");
        assert_eq!(&arena[8..], [7, 7, 7, 7]);
    }

    #[test]
    fn a_reservation_past_the_budget_refuses_unplaced() {
        let mut arena = vec![9u8; 3];
        assert!(arena_reserve(&mut arena, 512 * 1024 * 1024, 1).is_err());
        assert_eq!(arena, [9, 9, 9], "a refusal places nothing");
        // SAFETY: the fill never runs past the refusal.
        let filled =
            unsafe { arena_reserve_filled(&mut arena, usize::MAX, 1, |_| panic!("not filled")) };
        assert!(filled.is_err());
        assert_eq!(arena, [9, 9, 9]);
    }

    #[test]
    fn family_bytes_sum_with_the_padding() {
        let mut bytes = ArenaBytes::default();
        bytes.add(ArenaFamily::Geometry, 10);
        bytes.add(ArenaFamily::Sa, 4);
        bytes.add(ArenaFamily::Window, 2);
        bytes.add(ArenaFamily::Depth, 1);
        bytes.pad += 3;
        assert_eq!(bytes.total(), 20);
        let mut summed = ArenaBytes::default();
        summed += bytes;
        summed += bytes;
        assert_eq!(summed.total(), 40);
        assert_eq!(summed.geometry, 20);
    }

    #[test]
    fn window_bytes_sum_both_stages() {
        let vert = [
            (0x1000, Arc::from([0u8; 64])),
            (0x2000, Arc::from([0u8; 32])),
        ];
        let frag = [(0x3000, Arc::from([0u8; 16]))];
        assert_eq!(arena_window_bytes(&vert, &frag), 112);
        assert_eq!(arena_window_bytes(&[], &[]), 0);
    }

    #[test]
    fn reserve_estimate_prices_each_draw_whole() {
        // No shader draws, no reserve: a fixed-function
        // or empty scene places no uniforms.
        assert_eq!(arena_reserve_estimate([], 256), 0);
        // One draw: both banks, the depth block, four
        // alignment paddings and its window bytes.
        assert_eq!(
            arena_reserve_estimate([(128, 64, 112)], 256),
            128 + 64 + 28 * 4 + 4 * 256 + 112
        );
        // Draws sum, each carrying its own depth block
        // and padding; the alignment the device asks
        // for prices in exact.
        assert_eq!(
            arena_reserve_estimate([(128, 64, 0), (0, 0, 48)], 16),
            (128 + 64 + 28 * 4 + 4 * 16) + (28 * 4 + 4 * 16 + 48)
        );
        // The sum saturates instead of wrapping: a
        // wrapped estimate would reserve a small arena
        // and regrow through the whole plan.
        assert_eq!(
            arena_reserve_estimate([(usize::MAX, 1, 1)], 256),
            usize::MAX
        );
    }
    /// A window placement matches only the same spec,
    /// captured allocations, extents and alignment,
    /// and geometry keys compare their whole spelling.
    #[test]
    fn placement_and_geometry_key_arms() {
        let captured: Vec<(u32, Arc<[u8]>)> = vec![(0x1000, Arc::from([0u8; 8]))];
        let placement = WindowPlacement {
            spec: Vec::new(),
            captured: captured.clone(),
            extents: Some(vec![4]),
            align: 16,
            offset: 64,
        };
        assert!(placement.matches(&[], &captured, Some(&[4]), 16));
        assert!(!placement.matches(&[], &captured, Some(&[4]), 8));
        assert!(!placement.matches(&[], &captured, None, 16));
        let other: Vec<(u32, Arc<[u8]>)> = vec![(0x1000, Arc::from([0u8; 8]))];
        assert!(!placement.matches(&[], &other, Some(&[4]), 16));
        let source: Arc<[u8]> = Arc::from([0u8; 32]);
        let layout = vec![(0, 1, 2, [0; 4], 3)];
        let repack = RepackKey::with_hash(&source, 16, layout.clone(), layout_hash(&layout));
        assert!(repack == RepackKey::with_hash(&source, 16, layout.clone(), layout_hash(&layout)));
        assert!(repack != RepackKey::with_hash(&source, 32, layout.clone(), layout_hash(&layout)));
        assert!(ClampKey::new(&source, false, 10) == ClampKey::new(&source, false, 10));
        assert!(ClampKey::new(&source, false, 10) != ClampKey::new(&source, true, 10));
    }

}
