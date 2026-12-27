//! Scene lifecycle: the prerender and render command
//! pair, its submission and finish, and the upload
//! ring segments a scene records against. Fifth file
//! of the renderer restructure
//! (`docs/vulkan-restructure.md`, gate 3); the old
//! renderer calls everything here, so the command
//! pool, fence, submit order and ring buffers a scene
//! runs on are exactly what they were before the
//! move, spelled once.
//!
//! The pair is one command buffer carrying both
//! halves in sequence today: prerender records the
//! uploads, conversions, seed and transitions, then
//! render records the pass and its draws, then the
//! stores. Splitting it into two submitted buffers
//! would change which barrier edges are
//! cross-submission, so that split stays until the
//! dual-run gate can prove it; what lands here is
//! the pair's ownership and phase discipline, so
//! the split, when it comes, changes this file and
//! not every caller. Judging a scene stands in
//! `scene_gates` and `scene_surface_gates`, recorded
//! splits of this file. What stayed in the old tree:
//! planning a scene whole, the record sequencing
//! inside each half, and surface registration at
//! submission, which move with the planned types
//! they name.

use std::cell::Cell;

use ash::vk;

use super::VulkanError;
use super::device::Device;
use super::device_resources::host_buffer;
use super::frame::{
    UploadRing, allocate_primary_command, begin_command, create_command_pool, create_fence,
    reset_fence, submit_locked, wait_fence,
};

/// Where one scene stands in its lifecycle. The
/// phase is the single spelling of what the old
/// tree kept as a submitted flag beside a command
/// handle set at three different sites: a scene is
/// submitted exactly in [`ScenePhase::Submitted`],
/// and every transition names the step that makes
/// it, so a finish, a flush or a recycle cannot
/// disagree about whether the GPU may still be
/// reading what the scene named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScenePhase {
    /// Pooled or fresh: no recording stands.
    Idle,
    /// Recording the uploads and transitions that
    /// precede the pass.
    Prerender,
    /// Recording the pass, its draws and the
    /// stores behind it.
    Render,
    /// Recording ended; the caller submits, in
    /// pass order, when it chooses.
    Recorded,
    /// Submitted and not yet finished: the fence
    /// is what proves the scene done.
    Submitted,
    /// Finished: the fence was waited, or queue
    /// order behind a waited fence proved it.
    Finished,
}

/// One scene's command pair and the fence its
/// submission signals: the pool the pair allocates
/// from, the buffer both halves record into, and
/// the phase that says who may touch them. Pooled
/// with the scene's other fixed resources and
/// reset whole at recycle, exactly as the loose
/// pool, command, fence and flag were.
pub(crate) struct SceneCommands {
    pool: vk::CommandPool,
    command: Cell<vk::CommandBuffer>,
    fence: vk::Fence,
    phase: Cell<ScenePhase>,
}

impl SceneCommands {
    /// No pool or fence yet: the placeholder a
    /// resource set under construction holds until
    /// [`Self::open`] at the point the old tree
    /// created them, last, so an earlier failure
    /// creates neither.
    pub(crate) fn empty() -> Self {
        Self {
            pool: vk::CommandPool::null(),
            command: Cell::new(vk::CommandBuffer::null()),
            fence: vk::Fence::null(),
            phase: Cell::new(ScenePhase::Idle),
        }
    }

    /// Create the pool and the unsignaled fence a
    /// submission will signal. On failure the pool
    /// is destroyed again, as the partial resource
    /// set's drop destroyed it before.
    pub(crate) fn open(&mut self, device: &Device) -> Result<(), VulkanError> {
        self.pool = create_command_pool(device, false)?;
        match create_fence(device.handle(), false) {
            Ok(fence) => {
                self.fence = fence;
                Ok(())
            }
            Err(error) => {
                // SAFETY: nothing was allocated from
                // the pool or submitted.
                unsafe { device.handle().destroy_command_pool(self.pool, None) };
                self.pool = vk::CommandPool::null();
                Err(error)
            }
        }
    }

    /// Allocate the pair's buffer and begin the
    /// prerender half, one-time submit as every
    /// scene recording was. The handle answers for
    /// both halves; [`Self::begin_render`] marks
    /// where the second starts.
    pub(crate) fn begin_prerender(
        &self,
        device: &ash::Device,
    ) -> Result<vk::CommandBuffer, VulkanError> {
        debug_assert_eq!(self.phase.get(), ScenePhase::Idle);
        let command = allocate_primary_command(device, self.pool)?;
        self.command.set(command);
        begin_command(device, command, true)?;
        self.phase.set(ScenePhase::Prerender);
        Ok(command)
    }

    /// The prerender half is recorded; the pass
    /// begins. Called at the pass begin itself, so
    /// the phase cannot claim render while uploads
    /// are still recording, or the reverse.
    pub(crate) fn begin_render(&self) {
        debug_assert_eq!(self.phase.get(), ScenePhase::Prerender);
        self.phase.set(ScenePhase::Render);
    }

    /// End recording whole. The scene stands
    /// recorded until the caller submits it; queue
    /// order, and every barrier's cross-submission
    /// edge, is the caller's submission order,
    /// unchanged whether a pass submits at once or
    /// with its batch.
    pub(crate) fn end_recording(&self, device: &ash::Device) -> Result<(), VulkanError> {
        debug_assert_eq!(self.phase.get(), ScenePhase::Render);
        // SAFETY: recording continues on the live
        // command buffer this pair began.
        unsafe { device.end_command_buffer(self.command.get()) }?;
        self.phase.set(ScenePhase::Recorded);
        Ok(())
    }

    /// The recorded command buffer, for the submit
    /// batch that names it.
    pub(crate) fn command(&self) -> vk::CommandBuffer {
        self.command.get()
    }

    /// The fence this scene's submission signals:
    /// a batch fences only its last scene, whose
    /// signal queue order extends to the rest.
    pub(crate) fn fence(&self) -> vk::Fence {
        self.fence
    }

    /// Where the scene stands in its lifecycle.
    pub(crate) fn phase(&self) -> ScenePhase {
        self.phase.get()
    }

    /// Whether a submission may still be running:
    /// the drop that must idle before destroying,
    /// and the flush that must not submit twice,
    /// both read this one spelling.
    pub(crate) fn submitted(&self) -> bool {
        self.phase.get() == ScenePhase::Submitted
    }

    /// Finish the scene: submit it first where no
    /// batch already did, wait its fence unless
    /// the caller waited every fence together, and
    /// stand finished. The phase turns submitted
    /// before the submit, so a submit or wait error
    /// leaves the scene submitted and its drop
    /// idles before destroying, exactly as the flag
    /// the old tree set first did.
    pub(crate) fn complete(&self, device: &Device, waited: bool) -> Result<(), VulkanError> {
        if !self.submitted() {
            debug_assert_eq!(self.phase.get(), ScenePhase::Recorded);
            self.phase.set(ScenePhase::Submitted);
            submit_commands(device, &[[self.command.get()]], self.fence)?;
        }
        if !waited {
            // The fence was submitted on this device
            // and nothing has waited or reset it
            // since.
            wait_fence(device.handle(), self.fence)?;
        }
        self.phase.set(ScenePhase::Finished);
        Ok(())
    }

    /// Reset the pool and fence for the next scene
    /// of this shape, answering whether both resets
    /// held; a set either refuses drops whole. The
    /// caller has waited the fence, so nothing
    /// submitted still names the recording. The
    /// fence resets only where the pool did, as
    /// the short-circuit the old tree spelled.
    pub(crate) fn recycle_reset(&self, device: &ash::Device) -> bool {
        debug_assert_eq!(self.phase.get(), ScenePhase::Finished);
        self.command.set(vk::CommandBuffer::null());
        // SAFETY: the fence was waited before this
        // call, so the pool's recording is complete.
        if unsafe {
            device.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())
        }
        .is_err()
        {
            return false;
        }
        if reset_fence(device, self.fence).is_err() {
            return false;
        }
        self.phase.set(ScenePhase::Idle);
        true
    }

    /// Destroy the fence and pool, in the order the
    /// resource set's drop destroyed them. The
    /// caller has waited the fence or idled the
    /// device where the scene stood submitted.
    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: per the caller contract above;
        // null handles were never created.
        unsafe {
            if self.fence != vk::Fence::null() {
                device.destroy_fence(self.fence, None);
                self.fence = vk::Fence::null();
            }
            if self.pool != vk::CommandPool::null() {
                device.destroy_command_pool(self.pool, None);
                self.pool = vk::CommandPool::null();
            }
        }
        self.command.set(vk::CommandBuffer::null());
    }
}

/// Submit recorded scenes in pass order in one
/// queue submission, fenced by the last: queue
/// order proves the earlier passes done when that
/// fence signals. The caller passes exactly the
/// recorded-but-unsubmitted scenes, in order; each
/// stands submitted before the submit, so an error
/// part-way leaves every one marked and its drop
/// idles, as the flag the old tree set first did.
pub(crate) fn submit_batch(
    device: &Device,
    scenes: &mut [&mut SceneCommands],
) -> Result<(), VulkanError> {
    if scenes.is_empty() {
        return Ok(());
    }
    let commands: Vec<[vk::CommandBuffer; 1]> =
        scenes.iter().map(|scene| [scene.command()]).collect();
    let fence = scenes
        .last()
        .expect("scenes checked non-empty")
        .fence();
    for scene in scenes.iter() {
        debug_assert_eq!(scene.phase(), ScenePhase::Recorded);
        scene.phase.set(ScenePhase::Submitted);
    }
    submit_commands(device, &commands, fence)
}

/// The one submit spelling a scene finish and a
/// batch share: one submit info a command buffer,
/// under the queue lock taken here because both
/// callers' lock scope is the submit alone, fenced
/// by the fence the caller names. A single scene
/// submits from the stack, as its finish always
/// did; a batch builds its list.
fn submit_commands(
    device: &Device,
    commands: &[[vk::CommandBuffer; 1]],
    fence: vk::Fence,
) -> Result<(), VulkanError> {
    let queue = device.lock_queue();
    // SAFETY: the submits and the command buffers
    // they name outlive the call; the queue lock is
    // held, and every resource the recordings name
    // outlives the fence wait that finishes them.
    if commands.len() == 1 {
        let submit = vk::SubmitInfo::default().command_buffers(&commands[0]);
        submit_locked(device, &queue, &[submit], fence)?;
    } else {
        let submits: Vec<vk::SubmitInfo> = commands
            .iter()
            .map(|command| vk::SubmitInfo::default().command_buffers(command))
            .collect();
        submit_locked(device, &queue, &submits, fence)?;
    }
    Ok(())
}

/// One segment of a scene's upload ring: its host
/// buffer and memory, the persistent mapping the
/// CPU writes and reads through, and the placement
/// state that claims the scene's extent and rewinds
/// after the fence. The segment is created once
/// with its pooled set and claimed whole a scene,
/// so a steady scene allocates no buffer however
/// much it uploads.
struct RingSegment {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: usize,
    ring: UploadRing,
}

impl RingSegment {
    fn empty() -> Self {
        Self {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            mapped: 0,
            ring: UploadRing::new(0),
        }
    }

    /// Unmap and destroy, in the order the resource
    /// set's drop spelled for each buffer.
    fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: the scene finished or never
        // submitted, so nothing reads the buffer;
        // null handles were never created and a zero
        // mapping was never mapped.
        unsafe {
            if self.mapped != 0 {
                device.unmap_memory(self.memory);
                self.mapped = 0;
            }
            if self.buffer != vk::Buffer::null() {
                device.destroy_buffer(self.buffer, None);
                self.buffer = vk::Buffer::null();
            }
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
                self.memory = vk::DeviceMemory::null();
            }
        }
    }
}

/// Segment slots, in the order the old tree's
/// mapping array spelled them.
const ARENA: usize = 0;
const STAGING: usize = 1;
const READBACK: usize = 2;

/// The three ring segments one scene uploads and
/// reads back through: the arena its vertex, index
/// and uniform bytes bind from, the staging its
/// texture and seed copies read, and the readback
/// its stores and scratch write. Owned here whole
/// - creation, mapping, claim, rewind, destroy -
/// where the old tree kept three loose buffer,
/// memory and mapping triples in the resource set.
pub(crate) struct SceneRing {
    segments: [RingSegment; 3],
}

impl SceneRing {
    /// No buffers yet: the placeholder a resource
    /// set under construction holds until
    /// [`Self::create`] at the point the old tree
    /// created them.
    pub(crate) fn empty() -> Self {
        Self {
            segments: [RingSegment::empty(), RingSegment::empty(), RingSegment::empty()],
        }
    }

    /// Create the three host buffers at `sizes` -
    /// arena, staging, readback - and map each once
    /// for the set's life, so a pooled set writes
    /// and reads them with no map or unmap call a
    /// pass. Creation and mapping keep the old
    /// order whole: every buffer, then every
    /// mapping, so a failure leaves the same
    /// partial set for the drop to destroy.
    pub(crate) fn create(
        &mut self,
        device: &Device,
        sizes: [u64; 3],
    ) -> Result<(), VulkanError> {
        let usages = [
            vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                // Transfer-destination
                // unconditionally: a GPU window fill
                // copies an earlier surface into the
                // packed window block, and a pooled
                // shape's eligibility never rests on
                // which buffers the pool happened to
                // hold.
                | vk::BufferUsageFlags::TRANSFER_DST,
            vk::BufferUsageFlags::TRANSFER_SRC,
            // Storage as well as transfer: a mixed
            // patch dispatch writes its guest bytes
            // into the byte view's scratch in place.
            vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::STORAGE_BUFFER,
        ];
        for (segment, (size, usage)) in
            self.segments.iter_mut().zip(sizes.iter().zip(usages))
        {
            (segment.buffer, segment.memory) = host_buffer(device, *size, usage)?;
            segment.ring = UploadRing::new(*size);
        }
        for (segment, size) in self.segments.iter_mut().zip(sizes) {
            // SAFETY: the memory is host-visible and
            // coherent, sized `size`, and nothing
            // else maps it.
            let mapped = unsafe {
                device
                    .handle()
                    .map_memory(segment.memory, 0, size, vk::MemoryMapFlags::empty())
            }?;
            segment.mapped = mapped as usize;
        }
        Ok(())
    }

    /// The arena segment's buffer, bound for vertex,
    /// index, uniform and storage reads.
    pub(crate) fn arena_buffer(&self) -> vk::Buffer {
        self.segments[ARENA].buffer
    }

    /// The staging segment's buffer, the source of
    /// the texture and seed copies.
    pub(crate) fn staging_buffer(&self) -> vk::Buffer {
        self.segments[STAGING].buffer
    }

    /// The readback segment's buffer, the stores'
    /// and scratch's destination.
    pub(crate) fn readback_buffer(&self) -> vk::Buffer {
        self.segments[READBACK].buffer
    }

    /// The arena mapping's address, for the writes
    /// and the tests that read them back.
    #[cfg(test)]
    pub(crate) fn arena_mapped(&self) -> usize {
        self.segments[ARENA].mapped
    }

    /// The staging mapping's address.
    #[cfg(test)]
    pub(crate) fn staging_mapped(&self) -> usize {
        self.segments[STAGING].mapped
    }

    /// The readback mapping's address, read once
    /// the fence proves the copy finished.
    pub(crate) fn readback_mapped(&self) -> usize {
        self.segments[READBACK].mapped
    }

    /// Claim the scene's extent in every segment
    /// whole, answering whether all three fit;
    /// nothing claims where one refuses. The pool
    /// judged the fit before the set was taken, so
    /// a claim that refuses names a pool bug, not a
    /// scene shape, and the caller asserts it. The
    /// claim is the segment accounting the rewind
    /// answers: bytes claimed since the last
    /// recycle, against the one buffer each segment
    /// owns.
    pub(crate) fn claim(&mut self, sizes: [u64; 3]) -> bool {
        if self
            .segments
            .iter()
            .zip(sizes)
            .any(|(segment, size)| size > segment.ring.remaining())
        {
            return false;
        }
        for (segment, size) in self.segments.iter_mut().zip(sizes) {
            let placed = segment.ring.allocate(size, 1);
            debug_assert!(placed.is_some(), "remaining checked above");
        }
        true
    }

    /// Bytes claimed in each segment since the last
    /// rewind, arena, staging and readback.
    #[cfg(test)]
    pub(crate) fn claimed(&self) -> [u64; 3] {
        [
            self.segments[ARENA].ring.used(),
            self.segments[STAGING].ring.used(),
            self.segments[READBACK].ring.used(),
        ]
    }

    /// Rewind every segment whole. The caller has
    /// waited the scene's fence, so nothing
    /// submitted still reads the bytes being handed
    /// out again; a pooled set stands rewound.
    pub(crate) fn rewind(&mut self) {
        for segment in &mut self.segments {
            segment.ring.rewind();
        }
    }

    /// Copy `bytes` into the arena mapping at
    /// `offset`. The mapping is host-visible and
    /// coherent and sized for the write by the pool
    /// shape that created it, and nothing submitted
    /// reads it yet.
    pub(crate) fn write_arena(&self, offset: usize, bytes: &[u8]) {
        write_mapped(self.segments[ARENA].mapped, offset, bytes);
    }

    /// Copy `bytes` into the staging mapping at
    /// `offset`, under the arena write's contract.
    pub(crate) fn write_staging(&self, offset: usize, bytes: &[u8]) {
        write_mapped(self.segments[STAGING].mapped, offset, bytes);
    }

    /// Destroy every segment, readback first as the
    /// resource set's drop spelled them.
    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        for segment in self.segments.iter_mut().rev() {
            segment.destroy(device);
        }
    }
}

/// Copy `bytes` into a persistent host mapping at
/// `offset`, under the ring writes' contract.
fn write_mapped(mapped: usize, offset: usize, bytes: &[u8]) {
    debug_assert!(mapped != 0);
    // SAFETY: the caller owns the mapping's buffer
    // and no submission names it while this runs.
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            (mapped as *mut u8).add(offset),
            bytes.len(),
        );
    }
}

#[cfg(test)]
#[path = "scene_tests.rs"]
mod tests;
