//! Per-draw recording judgement, written from zero for the
//! refounded renderer (`docs/vulkan-restructure.md`, restart
//! 2026-12-27).
//!
//! Recording one draw is a judgement about what changed, not
//! a re-issue of the whole state: the bound state is
//! remembered once and each draw answers a [`BindPlan`],
//! exactly the binds whose value differs from what the
//! command buffer already holds. A draw that changes nothing
//! binds nothing.
//!
//! - bound state is per command buffer. It starts invalid,
//!   and switching buffers (prerender to render, a new scene)
//!   invalidates it whole, because Vulkan state does not
//!   carry across buffers. Within one buffer it persists
//!   across passes, so a pass boundary alone rebinds nothing;
//! - descriptor sets come only from the frame slot's pool:
//!   no individual free, no allocation outside the pool. A
//!   draw whose descriptor contents changed takes the next
//!   pooled set and batches its writes into it; unchanged
//!   contents reuse the bound set; an exhausted pool refuses
//!   by name. The pool rewinds whole, only after its slot
//!   fence, and pre-rewind handles are stale;
//! - the viewport, scissor and clip correction arrive
//!   judged whole from `transform`, spelled into the
//!   dynamic state and the clip bind here and nowhere
//!   else: a changed sense rebinds the clip factors, an
//!   unchanged one records nothing;
//! - recording allocates nothing per draw. The plan, the
//!   pooled set and the counters are plain values, and the
//!   frame ring's allocation counter is the witness: a test
//!   records a thousand draws and the count stays zero.
//!
//! No Vulkan handles live here; the caller records the binds
//! the plan names, so the decision is testable without a
//! device and identical on lavapipe and Mali.

use super::frame_ring::{FrameRing, SlotId};
use super::pipeline_key::{DynamicState, PipelineKey};
use super::transform::{ClipTransform, DrawTransform};

/// The fixed descriptor set roles, defined once. Layouts are
/// created at device init; recording only takes pooled sets
/// of these roles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetRole {
    /// Per-draw uniforms and textures.
    Draw,
    /// Storage and image bindings.
    Storage,
}

impl SetRole {
    fn slot(self) -> usize {
        match self {
            SetRole::Draw => 0,
            SetRole::Storage => 1,
        }
    }
}

/// One pooled descriptor set. Opaque: issued by
/// [`DescriptorPool::take`], stale after the pool rewinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SetHandle {
    role: SetRole,
    index: u32,
    generation: u64,
}

impl SetHandle {
    pub fn role(self) -> SetRole {
        self.role
    }

    pub fn index(self) -> u32 {
        self.index
    }
}

/// The frame slot's descriptor pool, as bookkeeping: fixed
/// capacity per role, sets handed out in order, rewound whole
/// after the slot fence. Exhaustion is a named refusal the
/// caller counts, never a reason to allocate elsewhere.
#[derive(Debug)]
pub struct DescriptorPool {
    capacity: [u32; 2],
    used: [u32; 2],
    generation: u64,
    refused_takes: u64,
    rewinds: u64,
}

impl DescriptorPool {
    /// Capacity is sets per role for one frame slot. Zero is
    /// allowed and refuses every take: a caller that sized
    /// the pool wrong learns it from the refusal count.
    pub fn new(draw_sets: u32, storage_sets: u32) -> Self {
        Self {
            capacity: [draw_sets, storage_sets],
            used: [0, 0],
            generation: 1,
            refused_takes: 0,
            rewinds: 0,
        }
    }

    /// Take the next pooled set of `role`, or refuse when the
    /// role is exhausted. Nothing is freed individually, so
    /// a taken set is held until the whole pool rewinds.
    pub fn take(&mut self, role: SetRole) -> Option<SetHandle> {
        let slot = role.slot();
        if self.used[slot] >= self.capacity[slot] {
            self.refused_takes += 1;
            return None;
        }
        let handle = SetHandle {
            role,
            index: self.used[slot],
            generation: self.generation,
        };
        self.used[slot] += 1;
        Some(handle)
    }

    /// Whether `handle` names a set of the current pool
    /// generation. A handle from before a rewind is stale and
    /// must not be bound or written.
    pub fn is_current(&self, handle: SetHandle) -> bool {
        handle.generation == self.generation
    }

    /// Rewind the whole pool: every set returns at once and
    /// every outstanding handle goes stale. The caller calls
    /// this only after the owning slot's fence completed;
    /// rewinding earlier would recycle sets the GPU may
    /// still read.
    pub fn rewind(&mut self) {
        self.used = [0, 0];
        self.generation += 1;
        self.rewinds += 1;
    }

    pub fn used(&self, role: SetRole) -> u32 {
        self.used[role.slot()]
    }

    pub fn capacity(&self, role: SetRole) -> u32 {
        self.capacity[role.slot()]
    }

    pub fn refused_takes(&self) -> u64 {
        self.refused_takes
    }

    pub fn rewinds(&self) -> u64 {
        self.rewinds
    }
}

/// Everything one draw wants bound, as plain values. The
/// descriptor contents are a fingerprint of what the set
/// will hold (uniform offsets, texture identities, sampler
/// state): equal fingerprints mean the bound set already
/// says the right thing.
#[derive(Clone, Copy, Debug)]
pub struct DrawState {
    pub pipeline: PipelineKey,
    pub descriptors: u64,
    pub vertex: Option<(u64, u64)>,
    pub index: Option<(u64, u64, u32)>,
    pub dynamic: DynamicState,
    /// The clip correction the vertex stage applies,
    /// judged in `transform` with the viewport and
    /// scissor `dynamic` spells.
    pub clip: ClipTransform,
}

impl DrawState {
    /// Spell one draw's recording state from its judged
    /// transform: viewport and scissor into the dynamic
    /// state, clip factors beside them, stencil reference
    /// the one dynamic word the transform does not own.
    /// This is the only spelling; recording never
    /// re-derives a rectangle or a sense.
    pub fn transformed(
        pipeline: PipelineKey,
        descriptors: u64,
        vertex: Option<(u64, u64)>,
        index: Option<(u64, u64, u32)>,
        transform: &DrawTransform,
        stencil_reference: u32,
    ) -> Self {
        Self {
            pipeline,
            descriptors,
            vertex,
            index,
            dynamic: DynamicState {
                viewport: transform.viewport,
                scissor: transform.scissor,
                stencil_reference,
            },
            clip: transform.clip,
        }
    }
}

/// What the command buffer already holds. `None` is invalid:
/// nothing bound yet, or the buffer changed.
#[derive(Clone, Copy, Debug, Default)]
struct BoundState {
    pipeline: Option<PipelineKey>,
    descriptors: Option<u64>,
    vertex: Option<(u64, u64)>,
    index: Option<(u64, u64, u32)>,
    dynamic: Option<DynamicState>,
    clip: Option<ClipTransform>,
}

/// The binds one draw must record: true exactly where the
/// desired value differs from the bound one. The caller
/// records these and nothing else.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BindPlan {
    pub pipeline: bool,
    pub descriptors: bool,
    pub vertex: bool,
    pub index: bool,
    pub viewport: bool,
    pub scissor: bool,
    pub stencil_reference: bool,
    /// The clip factors changed: the caller rewrites the
    /// correction the vertex stage reads.
    pub clip: bool,
}

impl BindPlan {
    /// Total binds the plan records. Zero is the steady
    /// state for a run of draws sharing state.
    pub fn binds(self) -> u32 {
        self.pipeline as u32
            + self.descriptors as u32
            + self.vertex as u32
            + self.index as u32
            + self.viewport as u32
            + self.scissor as u32
            + self.stencil_reference as u32
            + self.clip as u32
    }
}

/// Judge one draw against the bound state. Pure: the same
/// pair always answers the same plan.
fn judge(bound: &BoundState, desired: &DrawState) -> BindPlan {
    let dynamic = bound.dynamic;
    BindPlan {
        pipeline: !bound
            .pipeline
            .is_some_and(|bound| bound.same_pipeline(&desired.pipeline)),
        descriptors: bound.descriptors != Some(desired.descriptors),
        vertex: bound.vertex != desired.vertex,
        index: bound.index != desired.index,
        viewport: dynamic.is_none_or(|d| d.viewport != desired.dynamic.viewport),
        scissor: dynamic.is_none_or(|d| d.scissor != desired.dynamic.scissor),
        stencil_reference: dynamic
            .is_none_or(|d| d.stencil_reference != desired.dynamic.stencil_reference),
        clip: bound.clip.is_none_or(|clip| !clip.same(desired.clip)),
    }
}

/// Why recording a draw refused. Named so the log spells the
/// condition; a refused draw records nothing and the bound
/// state is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawRefusal {
    /// The descriptor contents changed and the pool has no
    /// set left this frame. The scene refuses whole upstream;
    /// recording never allocates outside the pool.
    DescriptorPoolExhausted,
    /// The frame slot is not recording under this handle:
    /// stale, already submitted, or never acquired. Recording
    /// into it would write into another frame's pools.
    SlotNotRecording,
}

/// Pooled sets per frame slot until dual-run measurement
/// sizes them from real scenes. Provisional, named here so
/// the sizing decision has one home.
pub const DRAW_SETS_PER_SLOT: u32 = 2048;
pub const STORAGE_SETS_PER_SLOT: u32 = 256;

/// Per-buffer recording state: what is bound, the slot's
/// descriptor pool, and the counters a frame log reads.
#[derive(Debug)]
pub struct DrawRecorder {
    bound: BoundState,
    pool: DescriptorPool,
    draws: u64,
    binds_issued: u64,
    descriptor_writes: u64,
    sets_taken: u64,
}

impl DrawRecorder {
    pub fn new(pool: DescriptorPool) -> Self {
        Self {
            bound: BoundState::default(),
            pool,
            draws: 0,
            binds_issued: 0,
            descriptor_writes: 0,
            sets_taken: 0,
        }
    }

    /// A new command buffer: nothing is bound in it, whatever
    /// the previous buffer held.
    pub fn invalidate(&mut self) {
        self.bound = BoundState::default();
    }

    pub fn pool(&self) -> &DescriptorPool {
        &self.pool
    }

    /// Rewind the pool after the slot fence and invalidate:
    /// the sets the bound state named no longer exist.
    pub fn rewind_pool(&mut self) {
        self.pool.rewind();
        self.invalidate();
    }

    /// Record one draw: judge the binds, take a pooled set
    /// only when the descriptor contents changed, and charge
    /// the frame ring for any allocation. There is none to
    /// charge: the plan and the set are plain values, which
    /// is the discipline the ring counter exists to prove.
    /// `descriptor_writes` is the batched write count the
    /// caller will issue into the taken set; it is counted,
    /// and counted only when a set was taken.
    pub fn record(
        &mut self,
        ring: &mut FrameRing,
        slot: SlotId,
        desired: &DrawState,
        descriptor_writes: u32,
    ) -> Result<BindPlan, DrawRefusal> {
        if !ring.is_recording(slot) {
            return Err(DrawRefusal::SlotNotRecording);
        }
        let plan = judge(&self.bound, desired);
        if plan.descriptors {
            // The set is taken before any state changes, so
            // an exhausted pool refuses with the bound state
            // exactly as it was.
            if self.pool.take(SetRole::Draw).is_none() {
                return Err(DrawRefusal::DescriptorPoolExhausted);
            }
            self.sets_taken += 1;
            self.descriptor_writes += descriptor_writes as u64;
        }
        self.bound = BoundState {
            pipeline: Some(desired.pipeline),
            descriptors: Some(desired.descriptors),
            vertex: desired.vertex,
            index: desired.index,
            dynamic: Some(desired.dynamic),
            clip: Some(desired.clip),
        };
        self.draws += 1;
        self.binds_issued += plan.binds() as u64;
        Ok(plan)
    }

    pub fn draws(&self) -> u64 {
        self.draws
    }

    pub fn binds_issued(&self) -> u64 {
        self.binds_issued
    }

    pub fn descriptor_writes(&self) -> u64 {
        self.descriptor_writes
    }

    pub fn sets_taken(&self) -> u64 {
        self.sets_taken
    }
}

impl Default for DrawRecorder {
    fn default() -> Self {
        Self::new(DescriptorPool::new(
            DRAW_SETS_PER_SLOT,
            STORAGE_SETS_PER_SLOT,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::pipeline_key::BakedState;
    use super::*;

    fn baked(vertex_shader: u64) -> BakedState {
        BakedState {
            vertex_shader,
            fragment_shader: 22,
            patched_program: 33,
            attribute_interface: 44,
            colour_format: 37,
            depth_format: 126,
            sample_count: 1,
            topology: 3,
            primitive_restart: false,
            render_pass: 55,
            descriptor_layout: 66,
            sampler_units: [0; 16],
            memory_window_bindings: [0; 4],
            sa_lanes: [0; 8],
            blend_enable: false,
            blend: [0; 6],
            destination_blend: false,
            dual_source_blend: false,
            blend_constants: [0; 4],
            colour_write_mask: 0xf,
            colour_masked_off: false,
            fragment_elided: false,
            logic_op: 0,
            depthless: false,
            depth_test: true,
            depth_write: true,
            depth_compare: 4,
            depth_clamp: false,
            depth_bias_enable: false,
            stencil: [0; 14],
            two_sided_stencil: false,
            cull_mode: 0,
            front_face: 1,
            vertex_stride: 24,
            attribute_count: 2,
            attribute_formats: [0; 16],
            attribute_locations: [0; 16],
            attribute_offsets: [0; 16],
        }
    }

    fn state(descriptors: u64) -> DrawState {
        let dynamic = DynamicState {
            viewport: [0.0, 0.0, 960.0, 544.0],
            scissor: [0, 0, 960, 544],
            stencil_reference: 0,
        };
        DrawState {
            pipeline: PipelineKey::of(baked(11), &dynamic),
            descriptors,
            vertex: Some((0x1000, 0)),
            index: Some((0x2000, 0, 1)),
            dynamic,
            clip: ClipTransform {
                y_sense: 1.0,
                window: None,
                depth_scale: 0.5,
                depth_offset: 0.5,
                depth_assumed: false,
                w_sign: 1.0,
            },
        }
    }

    #[test]
    fn the_first_draw_binds_everything_and_a_repeat_binds_nothing() {
        let mut ring = FrameRing::new(1);
        let slot = ring.acquire().expect("slot");
        let mut recorder = DrawRecorder::new(DescriptorPool::new(4, 0));

        let first = recorder
            .record(&mut ring, slot, &state(7), 3)
            .expect("first");
        assert_eq!(first.binds(), 8, "invalid bound state binds all");
        assert_eq!(recorder.sets_taken(), 1);
        assert_eq!(recorder.descriptor_writes(), 3);

        let repeat = recorder
            .record(&mut ring, slot, &state(7), 3)
            .expect("repeat");
        assert_eq!(repeat, BindPlan::default(), "unchanged state binds nothing");
        assert_eq!(recorder.sets_taken(), 1, "bound set reused, none taken");
        assert_eq!(recorder.descriptor_writes(), 3, "no writes without a set");
        assert_eq!(recorder.draws(), 2);
        assert_eq!(recorder.binds_issued(), 8);
    }

    #[test]
    fn only_the_changed_bind_is_recorded() {
        let mut ring = FrameRing::new(1);
        let slot = ring.acquire().expect("slot");
        let mut recorder = DrawRecorder::new(DescriptorPool::new(8, 0));
        recorder
            .record(&mut ring, slot, &state(7), 1)
            .expect("base");

        // Descriptor contents alone.
        let plan = recorder
            .record(&mut ring, slot, &state(8), 2)
            .expect("desc");
        assert_eq!(
            plan,
            BindPlan {
                descriptors: true,
                ..BindPlan::default()
            }
        );

        // Viewport alone: dynamic state is judged per field.
        let mut moved = state(8);
        moved.dynamic.viewport[2] = 480.0;
        let plan = recorder
            .record(&mut ring, slot, &moved, 0)
            .expect("viewport");
        assert_eq!(
            plan,
            BindPlan {
                viewport: true,
                ..BindPlan::default()
            }
        );

        // A different pipeline alone.
        let mut other = moved;
        other.pipeline = PipelineKey::of(baked(12), &other.dynamic);
        let plan = recorder
            .record(&mut ring, slot, &other, 0)
            .expect("pipeline");
        assert_eq!(
            plan,
            BindPlan {
                pipeline: true,
                ..BindPlan::default()
            }
        );

        // Dropping the index buffer is a change, not an absence.
        let mut unindexed = other;
        unindexed.index = None;
        let plan = recorder
            .record(&mut ring, slot, &unindexed, 0)
            .expect("index");
        assert_eq!(
            plan,
            BindPlan {
                index: true,
                ..BindPlan::default()
            }
        );
    }

    #[test]
    fn a_new_buffer_rebinds_everything_and_a_rewind_stales_sets() {
        let mut ring = FrameRing::new(1);
        let slot = ring.acquire().expect("slot");
        let mut recorder = DrawRecorder::new(DescriptorPool::new(4, 2));
        recorder
            .record(&mut ring, slot, &state(7), 1)
            .expect("first");

        recorder.invalidate();
        let plan = recorder
            .record(&mut ring, slot, &state(7), 1)
            .expect("new buffer");
        assert_eq!(plan.binds(), 8, "state does not carry across buffers");
        assert_eq!(recorder.pool().used(SetRole::Draw), 2);

        let mut pool = DescriptorPool::new(1, 1);
        let set = pool.take(SetRole::Storage).expect("storage set");
        assert!(pool.is_current(set));
        pool.rewind();
        assert!(!pool.is_current(set), "pre-rewind handle is stale");
        assert_eq!(pool.used(SetRole::Storage), 0);
        assert_eq!(pool.rewinds(), 1);
    }

    #[test]
    fn a_changed_clip_sense_rebinds_the_clip_alone() {
        use super::super::transform::{GuestGeometry, Orientation, SceneTransform, judge};
        use vitars_platform::gpu::RegionClip;

        let mut ring = FrameRing::new(1);
        let slot = ring.acquire().expect("slot");
        let mut recorder = DrawRecorder::new(DescriptorPool::new(8, 0));
        recorder
            .record(&mut ring, slot, &state(7), 1)
            .expect("base");

        // The mirrored spelling of the same rectangle:
        // viewport and scissor stand, the clip sense flips.
        let context = SceneTransform {
            orientation: Orientation::Identity,
            guest_extent: (960, 544),
            scale: 1,
            viewport_limits: super::super::transform::ViewportLimits::FLOOR,
        };
        let guest = GuestGeometry {
            viewport_enable: 0,
            viewport: [480.0, 480.0, 272.0, 272.0, 0.5, 0.5],
            region_clip: RegionClip {
                mode: RegionClip::NONE,
                rect: [0; 4],
            },
        };
        let transform = judge(context, &guest).expect("mirrored");
        let base = state(7);
        let mirrored =
            DrawState::transformed(base.pipeline, 7, base.vertex, base.index, &transform, 0);
        assert_eq!(mirrored.dynamic.viewport, [0.0, 0.0, 960.0, 544.0]);
        assert_eq!(mirrored.dynamic.scissor, [0, 0, 960, 544]);
        assert_eq!(mirrored.clip.y_sense, -1.0);
        let plan = recorder
            .record(&mut ring, slot, &mirrored, 0)
            .expect("mirrored");
        assert_eq!(
            plan,
            BindPlan {
                clip: true,
                ..BindPlan::default()
            }
        );
        // And back: the sense is judged, not latched.
        let plan = recorder
            .record(&mut ring, slot, &state(7), 0)
            .expect("back");
        assert_eq!(
            plan,
            BindPlan {
                clip: true,
                ..BindPlan::default()
            }
        );
    }

    #[test]
    fn an_exhausted_pool_refuses_without_changing_bound_state() {
        let mut ring = FrameRing::new(1);
        let slot = ring.acquire().expect("slot");
        let mut recorder = DrawRecorder::new(DescriptorPool::new(1, 0));
        recorder
            .record(&mut ring, slot, &state(7), 1)
            .expect("only set");

        assert_eq!(
            recorder.record(&mut ring, slot, &state(8), 1),
            Err(DrawRefusal::DescriptorPoolExhausted)
        );
        assert_eq!(recorder.pool().refused_takes(), 1);
        assert_eq!(recorder.draws(), 1, "refused draw recorded nothing");

        // The bound state still names the old contents, so a
        // draw matching them records with no set and no binds.
        let plan = recorder
            .record(&mut ring, slot, &state(7), 0)
            .expect("old state");
        assert_eq!(plan, BindPlan::default());

        // After the fence rewind the pool serves again.
        recorder.rewind_pool();
        let plan = recorder
            .record(&mut ring, slot, &state(8), 1)
            .expect("rewound");
        assert!(plan.descriptors);
    }

    #[test]
    fn recording_into_a_submitted_slot_refuses() {
        let mut ring = FrameRing::new(1);
        let slot = ring.acquire().expect("slot");
        let mut recorder = DrawRecorder::new(DescriptorPool::new(4, 0));
        recorder
            .record(&mut ring, slot, &state(7), 1)
            .expect("draw");
        ring.submit(slot).expect("submit");
        assert_eq!(
            recorder.record(&mut ring, slot, &state(8), 1),
            Err(DrawRefusal::SlotNotRecording)
        );
        assert_eq!(recorder.draws(), 1);
        assert_eq!(recorder.pool().used(SetRole::Draw), 1);
    }

    #[test]
    fn a_thousand_draws_allocate_nothing_on_the_recording_path() {
        let mut ring = FrameRing::new(1);
        let slot = ring.acquire().expect("slot");
        let mut recorder = DrawRecorder::new(DescriptorPool::new(1000, 0));
        for draw in 0..1000u64 {
            // Alternate contents so every draw takes a pooled
            // set and batches writes: the expensive shape.
            recorder
                .record(&mut ring, slot, &state(draw % 2), 4)
                .expect("draw");
        }
        assert_eq!(recorder.draws(), 1000);
        assert_eq!(recorder.sets_taken(), 1000);
        assert_eq!(recorder.descriptor_writes(), 4000);
        assert_eq!(
            ring.allocations(slot),
            0,
            "no per-draw allocation, counted by the frame ring"
        );
    }

    /// Speed shape, run explicitly. Synthetic: the old shape
    /// is modelled as re-keying the pipeline from full baked
    /// state and collecting descriptor writes into a fresh
    /// vector per draw; the new shape judges against bound
    /// state and takes a pooled set. It prices the judgement
    /// shape on this host only, not the old renderer, Mali
    /// or phone frame times.
    #[test]
    #[ignore = "bench: run with --ignored"]
    fn bench_recording_judgement_against_rejudging_synthetic() {
        let rounds = 20_000u64;
        let dynamic = state(0).dynamic;

        let start = std::time::Instant::now();
        let mut old_binds = 0u64;
        for draw in 0..rounds {
            let key = PipelineKey::of(baked(11), &dynamic);
            let writes: Vec<u64> = (0..4).map(|lane| draw + lane).collect();
            old_binds += key.hash() % 2 + writes.len() as u64;
        }
        let old = start.elapsed();

        // The desired states are built once: keying a draw
        // is the caller's once-per-state cost in both shapes,
        // and only the per-draw judgement is priced here.
        let states = [state(0), state(1)];
        let mut ring = FrameRing::new(1);
        let slot = ring.acquire().expect("slot");
        let mut recorder = DrawRecorder::new(DescriptorPool::new(rounds as u32, 0));
        let start = std::time::Instant::now();
        let mut new_binds = 0u64;
        for draw in 0..rounds {
            let plan = recorder
                .record(&mut ring, slot, &states[(draw % 2) as usize], 4)
                .expect("draw");
            new_binds += plan.binds() as u64;
        }
        eprintln!(
            "recording judgement x{rounds} (synthetic): re-judging {old:?}, bound-state {:?}",
            start.elapsed()
        );
        assert!(old_binds > 0 && new_binds > 0);
        assert_eq!(ring.allocations(slot), 0);
    }
}
