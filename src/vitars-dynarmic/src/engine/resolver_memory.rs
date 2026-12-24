//! Guest memory lent to a resolver worker: the core's
//! `GuestMemory` over the engine's shared pieces alone, so the
//! view is `Send` and computing a resolve job on a worker
//! thread needs neither a guest resume to finish nor the host
//! lock.
//!
//! The dispatch memory ([`HostMem`](super::HostMem)) cannot be
//! lent: it borrows a transient `&mut [u8]` over the region and
//! records code-page writes for its caller to invalidate at the
//! dispatch boundary. This view holds clones of the shared
//! pieces instead - the allocation, the stamp tracker, the page
//! table, the code-invalidation state - and invalidates
//! compiled code itself, immediately, where the dispatch memory
//! records and defers. Every other operation is the dispatch
//! memory's own, stamp discipline included: reads and borrows
//! reach the same bytes a guest store lands in, `protect_range`
//! arms the same pages, dirty answers come from the same
//! tracker with the same one-page overhang, and a write stamps
//! armed pages before its bytes exactly as a host write does.
//! Computing a job never writes guest bytes (its overlay refuses
//! writes loudly), but the trait is honoured whole anyway: a
//! silent no-op write reporting success would be a lie a future
//! caller could not see. Epoch advances are the stamp map's
//! own and keep its terms: serialised against other advances,
//! which computing under the snapshot lock already does.
//!
//! What lending does not settle is attach: this view existing
//! routes no job to any worker. The scene-scoped marks a full
//! compute touches, the miss finish that needs the host's
//! recorded formats, and applying a taken frame's job before
//! the presenter takes the frame are the remaining bars - see
//! `set_resolver_attached` in the core.

use super::*;

/// Guest memory lent to a resolver worker - see the module
/// docs. Built by
/// [`DynarmicEngine::resolver_memory`](super::DynarmicEngine::resolver_memory);
/// offsets are rebased from [`base`](Self::base), as every
/// core `GuestMemory`'s are.
pub struct ResolverMemory {
    shared: SharedMemory,
}

impl ResolverMemory {
    pub(super) fn new(shared: SharedMemory) -> Self {
        Self { shared }
    }

    /// The guest-region base this view's offsets rebase from,
    /// paired with the memory where both are known so a job
    /// computed over it cannot be handed another region's base.
    pub fn base(&self) -> u32 {
        self.shared.base
    }

    /// The guest address of rebased `off`, when it names one.
    fn guest_addr(&self, off: usize) -> Option<u32> {
        (off as u64)
            .checked_add(self.shared.base as u64)
            .and_then(|a| u32::try_from(a).ok())
    }

    /// Invalidate compiled code over rebased `[off, off + len)`
    /// a write just landed on, as the dispatch memory's caller
    /// does at its boundary - here at once, since a lent view
    /// has no boundary to defer to.
    fn invalidate_written(&self, off: usize, len: usize) {
        if let Some(addr) = self.guest_addr(off) {
            self.shared.invalidate_range(addr, len, InvalWriter::Host);
        }
    }
}

impl RuntimeMemory for ResolverMemory {
    fn len(&self) -> usize {
        self.shared.mem.len()
    }
    /// The bytes are this process's own allocation; `borrow`
    /// lends them in place, so a resolve job's prefetch overlay
    /// copies nothing and its dirty answers stay live.
    fn direct(&self) -> bool {
        true
    }
    fn read(&self, off: usize, buf: &mut [u8]) {
        // Bounds-checked like the dispatch memory's slice read:
        // an out-of-range caller panics, never copies past the
        // allocation.
        assert!(off.checked_add(buf.len()).is_some_and(|end| end <= self.len()));
        self.shared.mem.read_into(off, buf);
    }
    fn write(&mut self, off: usize, bytes: &[u8]) {
        // Stamp discipline per armed page, as the dispatch
        // memory's write: see `DirtyTracker::write_stamped_ranges`.
        let mem = &self.shared.mem;
        self.shared.dirty.write_stamped(off, bytes.len(), || {
            mem.view_mut()[off..off + bytes.len()].copy_from_slice(bytes)
        });
        self.invalidate_written(off, bytes.len());
    }
    fn stamp_authored_range(&self, off: usize, len: usize) {
        self.shared.dirty.stamp_authored_range(off, len);
    }
    fn write_authored(&mut self, off: usize, bytes: &[u8]) {
        // No stamp, as the dispatch memory's authored write:
        // the caller stamped the armed pages at the pre-bump
        // epoch, then armed and recorded before the write.
        self.shared.mem.view_mut()[off..off + bytes.len()].copy_from_slice(bytes);
        self.invalidate_written(off, bytes.len());
    }
    fn cas_u32(&mut self, off: usize, expect: u32, new: u32) -> u32 {
        // The stamp lands before the swap whether or not it
        // stores, as the dispatch memory's CAS: peeking first
        // would race a guest core writing `expect` in between.
        let mem = &self.shared.mem;
        let cur = self.shared.dirty.write_stamped(off, 4, || {
            cas_u32_bytes(&mut mem.view_mut()[off..off + 4], expect, new)
        });
        if cur == expect {
            self.invalidate_written(off, 4);
        }
        cur
    }
    fn load_u32_seqcst(&self, off: usize) -> u32 {
        load_u32_bytes(&self.shared.mem.view_mut()[off..off + 4])
    }
    fn store_u32_seqcst(&mut self, off: usize, v: u32) {
        let mem = &self.shared.mem;
        self.shared.dirty.write_stamped(off, 4, || {
            store_u32_bytes(&mut mem.view_mut()[off..off + 4], v)
        });
        self.invalidate_written(off, 4);
    }
    fn borrow(&self, off: usize, len: usize) -> Option<&[u8]> {
        // A transient view, never assumed exclusive: a guest
        // core may store through its page table while the slice
        // is held, exactly as hardware memory behaves. The
        // stamp accounting around a proof is what declines a
        // compare such a store overlapped.
        match self.shared.mem.view_mut().get(off..off.checked_add(len)?) {
            Some(bytes) => Some(bytes),
            None => None,
        }
    }
    fn note_stack_range(&self, off: usize, len: usize) {
        self.shared.dirty.note_stack_range(off, len);
    }
    fn dirty_since(&self, off: usize, len: usize, stamp: u8) -> Option<bool> {
        self.shared.dirty.dirty_since(off, len, stamp)
    }
    fn dirty_runs_since(
        &self,
        off: usize,
        len: usize,
        stamp: u8,
        out: &mut Vec<(usize, usize)>,
    ) -> Option<()> {
        self.shared.dirty.dirty_runs_since(off, len, stamp, out)
    }
    fn bump_dirty_epoch(&self) -> Option<(u8, bool)> {
        self.shared.dirty.bump_epoch()
    }
    fn dirty_epoch(&self) -> Option<u8> {
        Some(self.shared.dirty.epoch())
    }
    fn rebase_dirty_epoch(&self, floor: u8) -> Option<u8> {
        self.shared.dirty.rebase_epoch(floor)
    }
    fn protect_range(&self, off: usize, len: usize) {
        self.shared.protect_range(off, len);
    }
    fn stamp_map(&self) -> Option<Arc<dyn StampMap + Send + Sync>> {
        Some(self.shared.stamp_map.clone())
    }
    fn stamp_activity_range(&self, off: usize, len: usize) -> StampActivity {
        self.shared.dirty.activity_range(off, len)
    }
}
