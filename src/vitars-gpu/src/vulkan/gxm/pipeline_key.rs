//! The plan spares a pipeline-cache hit or a submitted
//! scene hands back for reuse. The key itself lives in
//! `crate::vulkan::pipeline_key` (the restructure's
//! ninth slice) and is re-exported by the parent
//! module; the spares stay here with the planned-draw
//! types they recycle, until those move.

use super::*;

/// Per-draw plan buffers kept for reuse: a pipeline-cache
/// hit frees the key's three lists and the draw's guest and
/// layout lists, so the next draw refills the same
/// allocations instead of allocating its own. Contents are
/// cleared on return; capacity alone carries over.
#[derive(Default)]
pub(super) struct PlanSpares {
    pub(super) vertex_layout: Vec<VertexLayoutAttr>,
    pub(super) sampler_units: Vec<u8>,
    pub(super) vertex_sampler_units: Vec<u8>,
    pub(super) guest_attrs: Vec<GuestAttr>,
    pub(super) packed: Vec<PackedAttr>,
    pub(super) layout_key: LayoutKey,
    /// Scene-level plan buffers: the arena and staging
    /// byte lists, the draw and texture lists and the
    /// geometry dedup map, returned after submission so
    /// the next scene refills the same allocations
    /// instead of allocating its own each scene.
    pub(super) arena: Vec<u8>,
    pub(super) staging: Vec<u8>,
    pub(super) staging_writes: Vec<StagingWrite>,
    pub(super) draws: Vec<PlannedDraw>,
    pub(super) textures: Vec<PlannedTexture>,
    pub(super) geometry:
        vitars_platform::fasthash::FxHashMap<(usize, usize), (Arc<[u8]>, u64)>,
    /// The scene dynamic-geometry dedup maps, returned
    /// cleared with the geometry map.
    pub(super) dynamic_packed:
        vitars_platform::fasthash::FxHashMap<RepackKey, (Arc<[u8]>, u64)>,
    pub(super) dynamic_clamped:
        vitars_platform::fasthash::FxHashMap<ClampKey, (Arc<[u8]>, u64, bool)>,
    /// The scene SA-bank arena dedup map, returned cleared
    /// with the geometry map.
    pub(super) sa_banks: vitars_platform::fasthash::FxHashMap<(usize, usize), (Arc<[u8]>, u64)>,
    /// The scene window and depth dedup maps, returned
    /// cleared with the geometry map; the window bucket
    /// lists pool beside their map.
    pub(super) window_blocks:
        vitars_platform::fasthash::FxHashMap<u64, Vec<WindowPlacement>>,
    pub(super) window_buckets: Vec<Vec<WindowPlacement>>,
    pub(super) depth_blocks: HashMap<DepthBlockKey, u64>,
    /// The scene depth-block memo list, returned
    /// cleared with the depth map.
    pub(super) depth_memo: Vec<(u64, [u32; 16], u64)>,
    /// The scene sampler memo list, returned cleared
    /// with the depth memo.
    pub(super) sampler_memo: Vec<(SamplerKey, usize)>,
    /// The planned draws' own binding lists, pooled:
    /// a draw spells its uniforms, textures and self
    /// refills into lists a submitted scene hands back
    /// cleared here, so the next scene's draws refill
    /// the same allocations instead of allocating a
    /// list a draw. The pools hold at most the draws
    /// of the largest chain planned before its scenes
    /// were absorbed, as the draw spare holds its
    /// largest scene.
    pub(super) uniform_lists: Vec<Vec<Binding>>,
    pub(super) texture_lists: Vec<Vec<PlannedTextureBind>>,
    pub(super) refill_lists: Vec<Vec<usize>>,
    /// The scene texture dedup indexes, returned cleared
    /// after planning so their maps refill instead of
    /// reallocating a scene.
    pub(super) dedup: TextureDedup,
}

/// Clear `list` into `spare`, keeping the larger
/// allocation: a small scene never shrinks the next
/// large one's spare, and the spare always stands
/// empty for the next refill.
pub(super) fn recycle<T>(spare: &mut Vec<T>, mut list: Vec<T>) {
    list.clear();
    if list.capacity() >= spare.capacity() {
        *spare = list;
    }
}

/// Take `spare`'s list out cleared for refill,
/// leaving the slot empty: the take half of the
/// spare discipline [`recycle`] returns under, so
/// a refill never spells take and clear apart.
pub(super) fn take_cleared<T>(spare: &mut Vec<T>) -> Vec<T> {
    let mut list = std::mem::take(spare);
    list.clear();
    list
}

/// Take `spare`'s map out cleared for refill, as
/// [`take_cleared`] does for lists.
pub(super) fn take_cleared_map<K, V, S: Default>(
    spare: &mut HashMap<K, V, S>,
) -> HashMap<K, V, S> {
    let mut map = std::mem::take(spare);
    map.clear();
    map
}

/// Clear `map` into `spare`, keeping the larger
/// allocation, as [`recycle`] does for lists.
pub(super) fn recycle_map<K, V, S>(
    spare: &mut HashMap<K, V, S>,
    mut map: HashMap<K, V, S>,
) {
    map.clear();
    if map.capacity() >= spare.capacity() {
        *spare = map;
    }
}

impl PlanSpares {
    /// Take the scene texture dedup indexes out for
    /// one scene's planning, leaving the slot empty.
    /// The slot stands cleared by [`Self::return_dedup`]
    /// or default after a refused scene dropped its
    /// indexes, so the take spells no clear of its own.
    pub(super) fn take_dedup(&mut self) -> TextureDedup {
        std::mem::take(&mut self.dedup)
    }

    /// Return a planned scene's dedup indexes cleared
    /// into their empty slot, keeping the map
    /// allocations for the next scene.
    pub(super) fn return_dedup(&mut self, mut dedup: TextureDedup) {
        dedup.clear();
        self.dedup = dedup;
    }

    /// Take back a key the pipeline cache did not keep,
    /// cleared for the next draw.
    pub(super) fn absorb_key(&mut self, key: PipelineKey) {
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
    pub(super) fn absorb_scene(&mut self, planned: &mut PlannedScene) {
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
        recycle_map(
            &mut self.geometry,
            std::mem::take(&mut planned.geometry),
        );
        recycle_map(
            &mut self.dynamic_packed,
            std::mem::take(&mut planned.dynamic_packed),
        );
        recycle_map(
            &mut self.dynamic_clamped,
            std::mem::take(&mut planned.dynamic_clamped),
        );
        recycle_map(
            &mut self.sa_banks,
            std::mem::take(&mut planned.sa_banks),
        );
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
        recycle(&mut self.depth_memo, std::mem::take(&mut planned.depth_memo));
        recycle(
            &mut self.sampler_memo,
            std::mem::take(&mut planned.sampler_memo),
        );
    }
}

