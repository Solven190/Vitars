//! SA uniforms and dynamic offsets, written from zero
//! for the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! One place spells how a draw's uniform blocks reach
//! the stages, so no recording site re-derives a rule a
//! black screen once taught:
//!
//! - a stage's SA bank binds only where its linked
//!   program declares lanes, at binding 0 of the stage's
//!   own set, with the range the declared lanes round up
//!   to whole vec4 registers. A range past the device's
//!   uniform range refuses by name before anything is
//!   placed. The bank's guest bytes land zero-padded or
//!   truncated to that range, never past it: a short
//!   capture reads zeroes in the lanes it did not carry,
//!   a long one binds only the lanes the program
//!   declared;
//! - banks place in the uniform upload ring at the
//!   device's uniform alignment, floored at one vec4,
//!   and a scene places each captured allocation once
//!   per declared range however many draws bind it:
//!   identity is the proof, never content, so two equal
//!   banks captured apart place apart and one bank read
//!   at two ranges places twice. A refused placement
//!   leaves the ring and the bank index as they stood;
//! - draws of one pipeline, destination need and buffer
//!   binding shape share their uniform sets where the
//!   layouts bind dynamically: the shared descriptor
//!   names the ring at offset zero with the group's
//!   largest range for that binding, and each draw binds
//!   its own offsets dynamically, in set-then-binding
//!   order. The shared range at a draw's offset must
//!   stay inside the ring buffer, so the buffer grows a
//!   tail pad for the group's worst overhang; a group
//!   whose pad passes the cap, whose layouts are not
//!   dynamic, or whose bindings outrun the five dynamic
//!   offset slots splits a set a draw while its
//!   neighbours keep sharing, its descriptors naming the
//!   exact offsets and its dynamic offsets standing at
//!   zero.
//!
//! Refusals name their family and carry the detail word
//! the log spells: the range or length that refused.
//! What this file does not do yet, named: guest draws do
//! not record through it, the memory-window and clip
//! blocks place through the same ring when their
//! recording wires, and no Vulkan handles live here; the
//! caller writes each fresh bank into the ring bytes,
//! spells [`DescriptorKind`] into its descriptor type
//! and records the binds the plan names.

use std::sync::Arc;

use vitars_platform::fasthash::FxHashMap;

use super::shader::{DescriptorKind, FRAGMENT_SA, VERTEX_SA};
use crate::vulkan::refusal::IneligibleReason;

/// The uniform ring's cap: past it a scene refuses whole
/// by name instead of growing the host allocation
/// without bound.
pub const UNIFORM_CAP: u64 = 512 * 1024 * 1024;

/// Buffer bindings one draw spells dynamic offsets for:
/// both SA banks, both memory windows and the clip
/// block. A sixth cannot bind dynamically and its group
/// falls back whole.
pub const MAX_BUFFER_BINDINGS: usize = 5;

/// Largest ring tail pad a shared range may ask for.
pub const SHARED_PAD_CAP: u64 = 1 << 20;

/// Bytes one SA vec4 register block carries: four lanes.
const SA_VEC4_BYTES: u64 = 16;

/// A named refusal: its family, and the detail word the
/// log record spells beside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub reason: IneligibleReason,
    pub detail: u64,
}

fn refuse(detail: u64) -> Refusal {
    Refusal {
        reason: IneligibleReason::ResourceLimit,
        detail,
    }
}

/// The device limits uniform judgement reads, as plain
/// values from the limit query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniformLimits {
    pub max_uniform_range: u64,
    pub min_uniform_align: u64,
    pub min_storage_align: u64,
}

impl UniformLimits {
    /// Where a uniform block places in the ring: the
    /// device's dynamic-offset alignment, floored at one
    /// vec4 so a block never starts inside a register
    /// block another block ended in.
    pub fn uniform_align(self) -> u64 {
        self.min_uniform_align.max(SA_VEC4_BYTES)
    }

    /// Where a storage block places: the uniform
    /// alignment raised to the storage alignment where
    /// the device asks more of storage offsets.
    pub fn storage_align(self) -> u64 {
        self.uniform_align().max(self.min_storage_align)
    }
}

/// Which stage's SA bank a binding names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaStage {
    Vertex,
    Fragment,
}

impl SaStage {
    /// The set the stage's bank binds in, from the fixed
    /// layout `shader` spells: vertex set 0, fragment
    /// set 1, binding 0 in each.
    pub fn set(self) -> u32 {
        match self {
            Self::Vertex => VERTEX_SA.set,
            Self::Fragment => FRAGMENT_SA.set,
        }
    }

    pub fn binding(self) -> u32 {
        match self {
            Self::Vertex => VERTEX_SA.binding,
            Self::Fragment => FRAGMENT_SA.binding,
        }
    }
}

/// The range a declared lane count binds: whole vec4
/// register blocks, so a program declaring five lanes
/// binds two blocks and reads zeroes past the fifth.
pub fn sa_range(lanes: u32) -> u64 {
    u64::from(lanes.div_ceil(4)) * SA_VEC4_BYTES
}

/// One stage's SA binding as judged before placement:
/// its stage and the range it binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaShape {
    pub stage: SaStage,
    pub range: u64,
}

impl SaShape {
    /// The descriptor kind the binding spells: dynamic
    /// where the pipeline's layouts bind dynamically, so
    /// draws through one pipeline share the set and
    /// differ only in offset.
    pub fn kind(self, dynamic: bool) -> DescriptorKind {
        dynamic_kind(DescriptorKind::Uniform, dynamic)
    }
}

/// Judge one stage's SA bank whole, once: no lanes, no
/// binding; a range past the device's uniform range
/// refuses by name, before any placement or dedup probe
/// could bind a shorter block than the program declared.
pub fn judge_sa(
    stage: SaStage,
    lanes: u32,
    limits: UniformLimits,
) -> Result<Option<SaShape>, Refusal> {
    if lanes == 0 {
        return Ok(None);
    }
    let range = sa_range(lanes);
    if range > limits.max_uniform_range {
        return Err(refuse(range));
    }
    Ok(Some(SaShape { stage, range }))
}

/// The descriptor kind a buffer binding spells under
/// dynamic or plain layouts. Only buffer kinds move;
/// the module declares the same blocks either way.
pub fn dynamic_kind(kind: DescriptorKind, dynamic: bool) -> DescriptorKind {
    match (kind, dynamic) {
        (DescriptorKind::Uniform, true) => DescriptorKind::UniformDynamic,
        (DescriptorKind::Storage, true) => DescriptorKind::StorageDynamic,
        _ => kind,
    }
}

/// One buffer binding a draw names: its set and binding
/// numbers, the ring offset and range it binds, and its
/// base descriptor kind before the dynamic spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferBinding {
    pub set: u32,
    pub binding: u32,
    pub offset: u64,
    pub range: u64,
    pub kind: DescriptorKind,
}

impl BufferBinding {
    /// The kind this binding's descriptor spells under
    /// the draw's layouts.
    pub fn spelled_kind(self, dynamic: bool) -> DescriptorKind {
        dynamic_kind(self.kind, dynamic)
    }
}

/// Where one block lands in the uniform ring: its
/// aligned offset, the head after it, and the padding
/// the placement spent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub offset: u64,
    pub end: u64,
    pub pad: u64,
}

/// The frame slot's uniform upload ring, as
/// bookkeeping: a head, a cap, and the placements,
/// refusals and padding it has judged. It rewinds
/// whole, only after its slot's fence; the caller owns
/// the bytes and writes each placement in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniformRing {
    head: u64,
    capacity: u64,
    placements: u64,
    refused: u64,
    pad: u64,
}

impl Default for UniformRing {
    fn default() -> Self {
        Self::new(UNIFORM_CAP)
    }
}

impl UniformRing {
    pub fn new(capacity: u64) -> Self {
        Self {
            head: 0,
            capacity,
            placements: 0,
            refused: 0,
            pad: 0,
        }
    }

    pub fn head(&self) -> u64 {
        self.head
    }

    pub fn placements(&self) -> u64 {
        self.placements
    }

    pub fn refused(&self) -> u64 {
        self.refused
    }

    pub fn pad(&self) -> u64 {
        self.pad
    }

    /// Place one block whole at `align`: the aligned
    /// offset and the new head, judged before the head
    /// moves, so a block past the cap or overflowing
    /// refuses by name and leaves the ring as it stood.
    pub fn place(&mut self, len: u64, align: u64) -> Result<Placement, Refusal> {
        let placed = (|| {
            let offset = self.head.checked_next_multiple_of(align.max(1))?;
            let end = offset.checked_add(len)?;
            (end <= self.capacity).then_some(Placement {
                offset,
                end,
                pad: offset - self.head,
            })
        })();
        match placed {
            Some(placement) => {
                self.head = placement.end;
                self.placements += 1;
                self.pad += placement.pad;
                Ok(placement)
            }
            None => {
                self.refused += 1;
                Err(refuse(len))
            }
        }
    }

    /// Rewind the ring whole. The caller calls this only
    /// after the owning slot's fence completed; rewinding
    /// earlier would recycle blocks the GPU may still
    /// read.
    pub fn rewind(&mut self) {
        self.head = 0;
    }
}

/// Write one captured bank into its placement: the
/// guest bytes whole up to the declared range, zeroes
/// past them. The zeroing is load-bearing where the
/// capture is shorter than its block, so the whole
/// destination spells, never only the copied part.
pub fn write_bank(dst: &mut [u8], source: &[u8]) {
    dst.fill(0);
    let take = dst.len().min(source.len());
    dst[..take].copy_from_slice(&source[..take]);
}

/// One draw's SA binding as placed: the buffer binding
/// it records, and whether this draw placed the bank
/// fresh, so the caller writes its bytes exactly once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaBinding {
    pub binding: BufferBinding,
    pub fresh: bool,
}

/// A scene's SA banks by captured allocation and
/// declared range: the capture hands one allocation to
/// every draw whose bank provably did not change, so a
/// repeat binds the placement already in the ring
/// instead of uploading the same bank a draw. Counters
/// name the hits and the bytes they saved, so a log can
/// say whether dedup stands where the plan priced it.
#[derive(Debug, Default)]
pub struct SaBanks {
    placed: FxHashMap<(usize, u64), (Arc<[u8]>, u64)>,
    hits: u64,
    hit_bytes: u64,
    uploads: u64,
    upload_bytes: u64,
}

impl SaBanks {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn hit_bytes(&self) -> u64 {
        self.hit_bytes
    }

    pub fn uploads(&self) -> u64 {
        self.uploads
    }

    pub fn upload_bytes(&self) -> u64 {
        self.upload_bytes
    }

    pub fn len(&self) -> usize {
        self.placed.len()
    }

    pub fn is_empty(&self) -> bool {
        self.placed.is_empty()
    }

    /// Bind one stage's bank for one draw: judge the
    /// lanes, answer the standing placement where this
    /// allocation already placed at this range, and
    /// place it fresh in the ring otherwise. One entry
    /// probe a stage: a miss places through the entry
    /// the probe already opened, and a refused placement
    /// leaves the index and its accounting untouched.
    pub fn bind(
        &mut self,
        ring: &mut UniformRing,
        stage: SaStage,
        lanes: u32,
        source: &Arc<[u8]>,
        limits: UniformLimits,
    ) -> Result<Option<SaBinding>, Refusal> {
        let Some(shape) = judge_sa(stage, lanes, limits)? else {
            return Ok(None);
        };
        let key = (Arc::as_ptr(source) as *const u8 as usize, shape.range);
        let (offset, fresh) = match self.placed.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry)
                if Arc::ptr_eq(&entry.get().0, source) =>
            {
                self.hits += 1;
                self.hit_bytes += shape.range;
                (entry.get().1, false)
            }
            entry => {
                let placement = ring.place(shape.range, limits.uniform_align())?;
                self.uploads += 1;
                self.upload_bytes += shape.range;
                match entry {
                    std::collections::hash_map::Entry::Occupied(mut entry) => {
                        *entry.get_mut() = (source.clone(), placement.offset);
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert((source.clone(), placement.offset));
                    }
                }
                (placement.offset, true)
            }
        };
        Ok(Some(SaBinding {
            binding: BufferBinding {
                set: stage.set(),
                binding: stage.binding(),
                offset,
                range: shape.range,
                kind: DescriptorKind::Uniform,
            },
            fresh,
        }))
    }

    /// Forget every placed bank whole, for the next
    /// scene against a rewound ring. The counters stand:
    /// they price the dedup across scenes, not one.
    pub fn clear(&mut self) {
        self.placed.clear();
    }
}

/// Ring bytes to reserve from the draws' uniform
/// estimate: both SA banks, the 28-word clip block,
/// four alignment paddings and the captured window
/// bytes a draw, summed saturating over the shader
/// draws as `(vert_sa, frag_sa, windows)` byte counts.
/// An estimate short of the placements costs a regrow
/// mid-plan, never a wrong byte: every placement judges
/// exact through [`UniformRing::place`].
pub fn uniform_reserve_estimate(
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

/// One draw's buffer bindings as the set plan reads
/// them, borrowed from its plan and pipeline.
#[derive(Clone, Copy, Debug)]
pub struct DrawUniforms<'a> {
    pub pipeline: usize,
    /// The pipeline's buffer layouts are dynamic types.
    pub dynamic: bool,
    pub needs_dest: bool,
    pub bindings: &'a [BufferBinding],
}

/// A draw's bindings in dynamic-offset order, in a
/// fixed array with their count: planning a scene
/// allocates none a draw. Kinds stand spelled under
/// the draw's layouts, as the shared descriptor and
/// the group shape both read them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrderedBindings {
    pub bindings: [BufferBinding; MAX_BUFFER_BINDINGS],
    pub count: usize,
}

impl OrderedBindings {
    pub fn as_slice(&self) -> &[BufferBinding] {
        &self.bindings[..self.count]
    }
}

/// Order one draw's bindings for dynamic offsets:
/// set, then binding, kinds spelled dynamic where the
/// layouts are. Past five bindings only the first five
/// spell, and the group judgement falls back whole on
/// the count, so the truncation never binds silently.
pub fn ordered(draw: &DrawUniforms<'_>) -> OrderedBindings {
    let mut bindings = [BufferBinding {
        set: 0,
        binding: 0,
        offset: 0,
        range: 0,
        kind: DescriptorKind::Uniform,
    }; MAX_BUFFER_BINDINGS];
    let count = draw.bindings.len().min(MAX_BUFFER_BINDINGS);
    for (slot, binding) in bindings.iter_mut().zip(draw.bindings) {
        *slot = BufferBinding {
            kind: binding.spelled_kind(draw.dynamic),
            ..*binding
        };
    }
    bindings[..count].sort_by_key(|binding| (binding.set, binding.binding));
    OrderedBindings { bindings, count }
}

/// One draw's dynamic offsets, in binding order, with
/// how many of the five slots bind: empty where its
/// layouts are not dynamic, zeroed where its group fell
/// back and its descriptors name the exact offsets. The
/// ring cap keeps every placed offset inside the word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynamicOffsets {
    pub values: [u32; MAX_BUFFER_BINDINGS],
    pub count: usize,
}

impl DynamicOffsets {
    pub fn as_slice(&self) -> &[u32] {
        &self.values[..self.count]
    }
}

/// One group of draws sharing their uniform sets: a
/// judged group's draws where it shares, one draw
/// where its group fell back. A sharing group's
/// bindings name offset zero and the group's largest
/// range a binding; a fallen group's name its draw's
/// exact offsets and ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UniformGroup {
    pub pipeline: usize,
    pub needs_dest: bool,
    pub shared: bool,
    /// Bindings in dynamic-offset order: set, then
    /// binding, kinds spelled as the descriptors spell.
    pub bindings: Vec<BufferBinding>,
}

/// A scene's uniform set plan, exact for pool
/// accounting: groups in draw order, each draw's group
/// and dynamic offsets, the ring tail pad the shared
/// ranges ask for, and the descriptor and write counts
/// allocation will spend on the uniform sets. Texture
/// sets deduplicate apart and count apart.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UniformSetPlan {
    pub groups: Vec<UniformGroup>,
    pub draw_group: Vec<usize>,
    pub offsets: Vec<DynamicOffsets>,
    /// Descriptor counts by pool slot: uniform, storage,
    /// sampled image, sampler, input attachment, dynamic
    /// uniform, dynamic storage. The destination binding
    /// is included; texture pairs are not.
    pub descriptors: [u32; 7],
    pub writes: u32,
    /// Tail bytes the ring buffer grows past the arena
    /// length so every shared range stays inside it at
    /// each draw's offset.
    pub arena_pad: u64,
    /// Candidate groups that split a set a draw, and the
    /// draws in them: the fallback's frequency and cost,
    /// counted for the timing line.
    pub fallback_groups: u32,
    pub fallback_draws: u32,
}

impl UniformSetPlan {
    /// Uniform descriptor sets the plan allocates:
    /// sets 0, 1 and 3 a group, empty layouts included
    /// so set numbers never shift.
    pub fn sets(&self) -> u32 {
        self.groups.len() as u32 * 3
    }
}

/// A candidate group's identity: pipeline, destination
/// need, and the ordered binding shape with its length.
/// Offsets and ranges differ a draw and ride the dynamic
/// offsets; the shape is what one shared set can spell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GroupKey {
    pipeline: usize,
    needs_dest: bool,
    shape: [(u32, u32, u8); MAX_BUFFER_BINDINGS],
    shape_len: usize,
}

fn kind_code(kind: DescriptorKind) -> u8 {
    match kind {
        DescriptorKind::Uniform => 0,
        DescriptorKind::Storage => 1,
        DescriptorKind::SampledImage => 2,
        DescriptorKind::Sampler => 3,
        DescriptorKind::InputAttachment => 4,
        DescriptorKind::UniformDynamic => 5,
        DescriptorKind::StorageDynamic => 6,
    }
}

fn group_key(draw: &DrawUniforms<'_>, bindings: &[BufferBinding]) -> GroupKey {
    let mut shape = [(0, 0, 0); MAX_BUFFER_BINDINGS];
    for (slot, binding) in shape.iter_mut().zip(bindings) {
        *slot = (binding.set, binding.binding, kind_code(binding.kind));
    }
    GroupKey {
        pipeline: draw.pipeline,
        needs_dest: draw.needs_dest,
        shape,
        shape_len: bindings.len(),
    }
}

/// One candidate group under judgement: its shared
/// ranges' worst ring overhang, its draw count, whether
/// it splits a set a draw, and its emitted group slot
/// once a draw has claimed it.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    pad: u64,
    draws: u32,
    fallback: bool,
    slot: usize,
}

/// The uniform set planner, holding the plan buffers a
/// submitted scene hands back cleared, so a steady scene
/// allocates none of them. Bucket and binding lists
/// pool beside their owners.
#[derive(Debug, Default)]
pub struct UniformPlanner {
    ordered: Vec<OrderedBindings>,
    candidates: Vec<UniformGroup>,
    candidate_state: Vec<Candidate>,
    group_index: FxHashMap<GroupKey, usize>,
    binding_pool: Vec<Vec<BufferBinding>>,
    groups: Vec<UniformGroup>,
    draw_group: Vec<usize>,
    offsets: Vec<DynamicOffsets>,
}

impl UniformPlanner {
    pub fn new() -> Self {
        Self::default()
    }

    fn bindings(&mut self) -> Vec<BufferBinding> {
        let mut bindings = self.binding_pool.pop().unwrap_or_default();
        bindings.clear();
        bindings
    }

    /// Take back a submitted scene's plan, cleared for
    /// the next scene. The larger allocation stands
    /// where a spare already holds one.
    pub fn absorb(&mut self, mut plan: UniformSetPlan) {
        for group in &mut plan.groups {
            let mut bindings = std::mem::take(&mut group.bindings);
            bindings.clear();
            self.binding_pool.push(bindings);
        }
        recycle(&mut self.groups, plan.groups);
        recycle(&mut self.draw_group, plan.draw_group);
        recycle(&mut self.offsets, plan.offsets);
    }

    /// Plan a scene's uniform sets whole: candidate
    /// groups by pipeline, destination need and binding
    /// shape, each judged for sharing against the ring
    /// length its shared ranges must stay inside, then
    /// final groups and dynamic offsets in draw order.
    /// `dest_input` spells the destination binding's
    /// descriptor slot, input attachment or sampled.
    pub fn plan(
        &mut self,
        draws: &[DrawUniforms<'_>],
        dest_input: bool,
        arena_len: u64,
    ) -> UniformSetPlan {
        // Each draw's bindings in dynamic-offset order,
        // once: the grouping, the pad, the offsets and
        // the fallback all read the same ordering.
        let mut ordered_draws = std::mem::take(&mut self.ordered);
        ordered_draws.clear();
        ordered_draws.extend(draws.iter().map(ordered));

        let mut candidates = std::mem::take(&mut self.candidates);
        candidates.clear();
        let mut candidate_state = std::mem::take(&mut self.candidate_state);
        candidate_state.clear();
        let mut groups = std::mem::take(&mut self.groups);
        groups.clear();
        let mut draw_group = std::mem::take(&mut self.draw_group);
        draw_group.clear();
        draw_group.reserve(draws.len());
        let mut group_index = std::mem::take(&mut self.group_index);
        group_index.clear();
        for (draw, ordered) in draws.iter().zip(&ordered_draws) {
            let bindings = ordered.as_slice();
            let key = group_key(draw, bindings);
            // One entry probe a draw: a first group places
            // through the entry its probe opened, never
            // re-hashing the shape to insert it.
            let slot = match group_index.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let mut held = self.bindings();
                    held.extend(bindings.iter().map(|binding| BufferBinding {
                        offset: 0,
                        ..*binding
                    }));
                    candidates.push(UniformGroup {
                        pipeline: draw.pipeline,
                        needs_dest: draw.needs_dest,
                        shared: true,
                        bindings: held,
                    });
                    candidate_state.push(Candidate {
                        pad: 0,
                        draws: 0,
                        fallback: false,
                        slot: usize::MAX,
                    });
                    let slot = candidates.len() - 1;
                    entry.insert(slot);
                    slot
                }
            };
            // A draw whose layouts are not dynamic, or
            // whose bindings outrun the dynamic-offset
            // array, refuses sharing for its whole group:
            // one shared set cannot spell its descriptors.
            let state = &mut candidate_state[slot];
            state.draws += 1;
            state.fallback |= !(draw.dynamic && draw.bindings.len() <= MAX_BUFFER_BINDINGS);
            for (held, new) in candidates[slot].bindings.iter_mut().zip(bindings) {
                held.range = held.range.max(new.range);
            }
            draw_group.push(slot);
        }
        group_index.clear();
        self.group_index = group_index;

        // The pad judged a group: the shared range at a
        // draw's offset must stay in the buffer, so the
        // group's tail pad is its draws' worst overhang.
        // Shape order aligns a draw's bindings with the
        // group's one for one. A group already fallen
        // asks for no pad.
        for (ordered, &slot) in ordered_draws.iter().zip(&draw_group) {
            if candidate_state[slot].fallback {
                continue;
            }
            let pad = ordered
                .as_slice()
                .iter()
                .zip(&candidates[slot].bindings)
                .map(|(binding, held)| {
                    binding
                        .offset
                        .saturating_add(held.range)
                        .saturating_sub(arena_len)
                })
                .max()
                .unwrap_or(0);
            let state = &mut candidate_state[slot];
            state.pad = state.pad.max(pad);
        }
        let mut arena_pad = 0u64;
        let mut fallback_groups = 0u32;
        let mut fallback_draws = 0u32;
        for state in candidate_state.iter_mut() {
            if state.pad > SHARED_PAD_CAP {
                state.fallback = true;
            }
            if state.fallback {
                fallback_groups += 1;
                fallback_draws += state.draws;
            } else {
                arena_pad = arena_pad.max(state.pad);
            }
        }

        // Final groups in draw order: a sharing group
        // emitted at its first draw with its candidate
        // bindings whole, a fallen group a set a draw
        // naming exact offsets and binding zero
        // dynamically.
        let mut offsets = std::mem::take(&mut self.offsets);
        offsets.clear();
        offsets.reserve(draws.len());
        for (index, (draw, ordered)) in draws.iter().zip(&ordered_draws).enumerate() {
            let bindings = ordered.as_slice();
            let candidate = draw_group[index];
            if candidate_state[candidate].fallback {
                let mut held = self.bindings();
                held.extend_from_slice(bindings);
                groups.push(UniformGroup {
                    pipeline: draw.pipeline,
                    needs_dest: draw.needs_dest,
                    shared: false,
                    bindings: held,
                });
                draw_group[index] = groups.len() - 1;
                offsets.push(DynamicOffsets {
                    values: [0; MAX_BUFFER_BINDINGS],
                    count: if draw.dynamic { ordered.count } else { 0 },
                });
            } else {
                if candidate_state[candidate].slot == usize::MAX {
                    let held = std::mem::take(&mut candidates[candidate].bindings);
                    groups.push(UniformGroup {
                        pipeline: draw.pipeline,
                        needs_dest: draw.needs_dest,
                        shared: true,
                        bindings: held,
                    });
                    candidate_state[candidate].slot = groups.len() - 1;
                }
                draw_group[index] = candidate_state[candidate].slot;
                let mut dynamic = [0u32; MAX_BUFFER_BINDINGS];
                for (slot, binding) in dynamic.iter_mut().zip(bindings) {
                    *slot = binding.offset as u32;
                }
                offsets.push(DynamicOffsets {
                    values: dynamic,
                    count: ordered.count,
                });
            }
        }
        // Candidate shells return cleared; a fallen
        // group's binding list pools, a sharing group's
        // moved whole into the plan and returns with it.
        for candidate in &mut candidates {
            let mut bindings = std::mem::take(&mut candidate.bindings);
            if bindings.capacity() > 0 {
                bindings.clear();
                self.binding_pool.push(bindings);
            }
        }
        candidates.clear();
        self.candidates = candidates;
        candidate_state.clear();
        self.candidate_state = candidate_state;
        ordered_draws.clear();
        self.ordered = ordered_draws;

        let mut descriptors = [0u32; 7];
        let mut writes = 0u32;
        for group in &groups {
            for binding in &group.bindings {
                descriptors[kind_code(binding.kind) as usize] += 1;
                writes += 1;
            }
            if group.needs_dest {
                descriptors[if dest_input { 4 } else { 2 }] += 1;
                writes += 1;
            }
        }
        UniformSetPlan {
            groups,
            draw_group,
            offsets,
            descriptors,
            writes,
            arena_pad,
            fallback_groups,
            fallback_draws,
        }
    }
}

/// Clear `list` into `spare`, keeping the larger
/// allocation: a small scene never shrinks the next
/// large one's spare, and the spare always stands
/// empty for the next refill.
fn recycle<T>(spare: &mut Vec<T>, mut list: Vec<T>) {
    list.clear();
    if list.capacity() >= spare.capacity() {
        *spare = list;
    }
}

#[cfg(test)]
#[path = "uniforms_dual_run_test.rs"]
mod dual_run_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> UniformLimits {
        UniformLimits {
            max_uniform_range: 64 * 1024,
            min_uniform_align: 256,
            min_storage_align: 64,
        }
    }

    #[test]
    fn sa_judgement_names_set_range_and_refusal() {
        assert_eq!(judge_sa(SaStage::Vertex, 0, limits()), Ok(None));
        assert_eq!(sa_range(1), 16);
        assert_eq!(sa_range(4), 16);
        assert_eq!(sa_range(5), 32);
        let shape = judge_sa(SaStage::Fragment, 5, limits())
            .expect("judged")
            .expect("binding");
        assert_eq!(shape.stage.set(), 1);
        assert_eq!(shape.stage.binding(), 0);
        assert_eq!(shape.range, 32);
        assert_eq!(shape.kind(true), DescriptorKind::UniformDynamic);
        assert_eq!(shape.kind(false), DescriptorKind::Uniform);
        // The range itself may bind; past it refuses.
        let exact = UniformLimits {
            max_uniform_range: 32,
            ..limits()
        };
        assert!(judge_sa(SaStage::Vertex, 8, exact).is_ok());
        let refusal = judge_sa(SaStage::Vertex, 9, exact).expect_err("past range");
        assert_eq!(refusal.reason, IneligibleReason::ResourceLimit);
        assert_eq!(refusal.detail, 48);
        assert_eq!(limits().uniform_align(), 256);
        assert_eq!(limits().storage_align(), 256);
        let small = UniformLimits {
            min_uniform_align: 1,
            min_storage_align: 32,
            ..limits()
        };
        assert_eq!(small.uniform_align(), 16);
        assert_eq!(small.storage_align(), 32);
    }

    #[test]
    fn the_ring_places_aligned_and_refuses_whole() {
        let mut ring = UniformRing::new(1024);
        assert_eq!(
            ring.place(16, 256).expect("first"),
            Placement {
                offset: 0,
                end: 16,
                pad: 0
            }
        );
        assert_eq!(
            ring.place(32, 256).expect("second"),
            Placement {
                offset: 256,
                end: 288,
                pad: 240
            }
        );
        assert_eq!(ring.pad(), 240);
        assert!(ring.place(2048, 16).is_err());
        assert_eq!(ring.head(), 288, "refusal leaves the head");
        assert_eq!(ring.refused(), 1);
        assert!(ring.place(u64::MAX, 16).is_err());
        ring.rewind();
        assert_eq!(ring.head(), 0);
        assert_eq!(ring.place(16, 1).expect("rewound").offset, 0);
    }

    #[test]
    fn banks_dedup_by_identity_and_range() {
        let bank: Arc<[u8]> = Arc::from(vec![7u8; 64]);
        let equal: Arc<[u8]> = Arc::from(vec![7u8; 64]);
        let mut ring = UniformRing::default();
        let mut banks = SaBanks::new();
        let first = banks
            .bind(&mut ring, SaStage::Vertex, 4, &bank, limits())
            .expect("bind")
            .expect("binding");
        assert!(first.fresh);
        assert_eq!(first.binding.offset, 0);
        // The same allocation at the same range, the
        // other stage included, binds the standing place.
        let again = banks
            .bind(&mut ring, SaStage::Fragment, 4, &bank, limits())
            .expect("bind")
            .expect("binding");
        assert!(!again.fresh);
        assert_eq!(again.binding.offset, first.binding.offset);
        assert_eq!(again.binding.set, 1);
        assert_eq!((banks.hits(), banks.hit_bytes()), (1, 16));
        // Equal content captured apart places apart, and
        // one allocation at a wider range places again.
        let apart = banks
            .bind(&mut ring, SaStage::Vertex, 4, &equal, limits())
            .expect("bind")
            .expect("binding");
        assert!(apart.fresh);
        assert_eq!(apart.binding.offset, 256);
        let wider = banks
            .bind(&mut ring, SaStage::Vertex, 8, &bank, limits())
            .expect("bind")
            .expect("binding");
        assert!(wider.fresh);
        assert_eq!(wider.binding.range, 32);
        assert_eq!(banks.uploads(), 3);
        // No lanes binds nothing and probes nothing.
        assert_eq!(
            banks
                .bind(&mut ring, SaStage::Vertex, 0, &bank, limits())
                .expect("no lanes"),
            None
        );
        banks.clear();
        assert!(banks.is_empty());
        // A short capture zero-pads, a long one truncates.
        let mut dst = [0xffu8; 32];
        write_bank(&mut dst, &[1, 2, 3]);
        assert_eq!(&dst[..3], [1, 2, 3]);
        assert!(dst[3..].iter().all(|byte| *byte == 0));
        write_bank(&mut dst, &[9u8; 64]);
        assert!(dst.iter().all(|byte| *byte == 9));
        assert_eq!(
            uniform_reserve_estimate([(16, 32, 8)], 256),
            16 + 32 + 112 + 1024 + 8
        );
        assert_eq!(uniform_reserve_estimate([], 256), 0);
    }

    fn binding(set: u32, offset: u64, range: u64) -> BufferBinding {
        BufferBinding {
            set,
            binding: 0,
            offset,
            range,
            kind: DescriptorKind::Uniform,
        }
    }

    #[test]
    fn sharing_spells_shared_ranges_and_dynamic_offsets() {
        let a = [binding(3, 512, 112), binding(0, 0, 16), binding(1, 256, 32)];
        let b = [
            binding(0, 1024, 16),
            binding(1, 1280, 48),
            binding(3, 1536, 112),
        ];
        let draws = [
            DrawUniforms {
                pipeline: 7,
                dynamic: true,
                needs_dest: false,
                bindings: &a,
            },
            DrawUniforms {
                pipeline: 7,
                dynamic: true,
                needs_dest: false,
                bindings: &b,
            },
        ];
        let mut planner = UniformPlanner::new();
        let plan = planner.plan(&draws, false, 2048);
        assert_eq!(plan.groups.len(), 1);
        assert!(plan.groups[0].shared);
        // Shared ranges are the group's largest, offset
        // zero, kinds dynamic, in set order.
        assert_eq!(
            plan.groups[0]
                .bindings
                .iter()
                .map(|held| (held.set, held.offset, held.range, held.kind))
                .collect::<Vec<_>>(),
            [
                (0, 0, 16, DescriptorKind::UniformDynamic),
                (1, 0, 48, DescriptorKind::UniformDynamic),
                (3, 0, 112, DescriptorKind::UniformDynamic),
            ]
        );
        assert_eq!(plan.offsets[0].as_slice(), [0, 256, 512]);
        assert_eq!(plan.offsets[1].as_slice(), [1024, 1280, 1536]);
        assert_eq!(plan.draw_group, [0, 0]);
        assert_eq!(plan.sets(), 3);
        assert_eq!(plan.descriptors[5], 3);
        assert_eq!(plan.writes, 3);
        assert_eq!(plan.arena_pad, 0);
        planner.absorb(plan);
        // The spares refill: the same scene plans the same.
        let plan = planner.plan(&draws, false, 2048);
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(plan.offsets[1].as_slice(), [1024, 1280, 1536]);
    }

    #[test]
    fn fallback_splits_a_set_a_draw_and_zeroes_offsets() {
        let a = [binding(0, 0, 16)];
        let b = [binding(0, 256, 16)];
        // Plain layouts: exact descriptors, no offsets.
        let plain = [
            DrawUniforms {
                pipeline: 1,
                dynamic: false,
                needs_dest: true,
                bindings: &a,
            },
            DrawUniforms {
                pipeline: 1,
                dynamic: false,
                needs_dest: true,
                bindings: &b,
            },
        ];
        let mut planner = UniformPlanner::new();
        let plan = planner.plan(&plain, true, 512);
        assert_eq!(plan.groups.len(), 2);
        assert!(plan.groups.iter().all(|group| !group.shared));
        assert_eq!(plan.groups[1].bindings[0].offset, 256);
        assert_eq!(plan.groups[0].bindings[0].kind, DescriptorKind::Uniform);
        assert_eq!(plan.offsets[0].count, 0);
        assert_eq!(plan.fallback_groups, 1);
        assert_eq!(plan.fallback_draws, 2);
        // The destination counts an input attachment a group.
        assert_eq!(plan.descriptors[4], 2);
        assert_eq!(plan.descriptors[0], 2);
        // A pad past the cap falls back the same way,
        // offsets zeroed at the binding count.
        let wide_a = [binding(0, 0, SHARED_PAD_CAP + 288)];
        let wide_b = [binding(0, 256, 16)];
        let wide = [
            DrawUniforms {
                pipeline: 2,
                dynamic: true,
                needs_dest: false,
                bindings: &wide_a,
            },
            DrawUniforms {
                pipeline: 2,
                dynamic: true,
                needs_dest: false,
                bindings: &wide_b,
            },
        ];
        let plan = planner.plan(&wide, false, 272);
        assert_eq!(plan.groups.len(), 2);
        assert_eq!(plan.offsets[0].as_slice(), [0]);
        assert_eq!(plan.arena_pad, 0, "a fallen group asks no pad");
        // A pad at the cap still shares and names it.
        let at_cap_a = [binding(0, 0, SHARED_PAD_CAP)];
        let at_cap = [
            DrawUniforms {
                pipeline: 2,
                dynamic: true,
                needs_dest: false,
                bindings: &at_cap_a,
            },
            DrawUniforms {
                pipeline: 2,
                dynamic: true,
                needs_dest: false,
                bindings: &wide_b,
            },
        ];
        let plan = planner.plan(&at_cap, false, 272);
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(plan.arena_pad, SHARED_PAD_CAP - 16);
    }
}
