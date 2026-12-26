use super::*;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::sync::Mutex;

const PAGE: usize = 1 << 12;

/// Shared counters, readable while `GuestCtx` holds the memory mutably borrowed.
#[derive(Clone, Default)]
struct Counters {
    /// Times the epoch was advanced. The number this whole exercise is about.
    bumps: Rc<Cell<u32>>,
    /// Times the snapshot cache borrowed bytes to COMPARE them.
    borrows: Rc<Cell<u32>>,
    /// Times guest bytes were copied out through `read`.
    reads: Rc<Cell<u32>>,
    /// Guest bytes copied out through `read`, in total.
    bytes_read: Rc<Cell<u64>>,
    /// Times the epoch ran out and the map had to be wiped.
    wraps: Rc<Cell<u32>>,
    /// Times a proved range was re-armed for store trapping.
    protects: Rc<Cell<u32>>,
    /// Every range re-armed, in order: which pages a proof paid to re-protect.
    protect_ranges: Rc<RefCell<Vec<(usize, usize)>>>,
    /// Landing-accounting reads through the lent memory.
    activity_reads: Rc<Cell<u32>>,
    /// Dirty-run scans named through the lent memory.
    runs_scans: Rc<Cell<u32>>,
    /// Dirty scans through the guest memory.
    dirty_scans: Rc<Cell<u32>>,
}

/// Guest memory with a working dirty map: one byte per page holding the epoch of the last
/// store into it, and a one-byte epoch - the same shape, and the same `>=` comparison, as
/// the native host's `SharedView`.
struct StampedMemory {
    bytes: Vec<u8>,
    // Shared so a lent stamp map can be taken over the same map,
    // as the engine lends its tracker.
    map: Arc<Vec<AtomicU8>>,
    stack: Arc<Vec<AtomicBool>>,
    epoch: Arc<AtomicU8>,
    // The landing accounting, shared with the lent map as the
    // engine's tracker shares it: a guest store completes a
    // landing here, so a proof window either side of one
    // declines exactly as it declines on the engine.
    activity: Arc<Mutex<StampActivity>>,
    c: Counters,
}

/// The stamp map lent without the memory: same atomics, no
/// bytes, plus the landing accounting a lent map owes the proof
/// code - settable here so a test can hold a stamper in flight
/// across a proof, or complete one during its scan.
#[derive(Clone)]
struct LentStampMap {
    map: Arc<Vec<AtomicU8>>,
    stack: Arc<Vec<AtomicBool>>,
    epoch: Arc<AtomicU8>,
    activity: Arc<Mutex<StampActivity>>,
    /// Stamp landings still to complete during a scan, one per
    /// scan - the activity-retry fixture.
    complete_on_scan: Arc<AtomicU32>,
    /// Panic inside the next scan: the worker-panic fixture.
    panic_on_scan: Arc<AtomicBool>,
    /// Dirty scans run, so a dedup test counts scans, not
    /// outcomes a rescan would answer the same way.
    scans: Arc<AtomicU32>,
    /// Block inside the next scan until released, signalling
    /// entry first: the lock-order fixture.
    block_on_scan: Option<Arc<Mutex<Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>>>>,
    /// A backing that cannot renumber: the arm falls back to
    /// the wrap, as `rebase_epoch_if_exhausted` allows.
    rebase_refused: Arc<AtomicBool>,
}

impl LentStampMap {
    /// This map paired with `base`, as the engine pairs its own.
    fn handle(&self, base: u32) -> StampHandle {
        StampHandle::new(Arc::new(self.clone()), base)
    }
}

impl StampMap for LentStampMap {
    fn dirty_since(&self, off: usize, len: usize, stamp: u8) -> Option<bool> {
        self.scans.fetch_add(1, Ordering::SeqCst);
        if self.panic_on_scan.swap(false, Ordering::SeqCst) {
            panic!("stamp scan panic fixture");
        }
        if let Some(block) = &self.block_on_scan
            && let Some((entered, release)) = block.lock().unwrap().take()
        {
            let _ = entered.send(());
            let _ = release.recv();
        }
        if self
            .complete_on_scan
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok()
        {
            // A stamper completing during the scan.
            self.activity.lock().unwrap().completed += 1;
        }
        if len == 0 {
            return Some(false);
        }
        let first = (off >> 12).saturating_sub(1);
        let last = ((off + len - 1) >> 12).min(self.map.len() - 1).max(first);
        Some(
            self.map[first..=last]
                .iter()
                .zip(&self.stack[first..=last])
                .any(|(s, stack)| {
                    stack.load(Ordering::SeqCst) || s.load(Ordering::SeqCst) >= stamp
                }),
        )
    }
    fn bump_epoch(&self) -> Option<(u8, bool)> {
        let next = self.epoch.load(Ordering::SeqCst).wrapping_add(1);
        if next == 0 || next == u8::MAX {
            for s in self.map.iter() {
                s.store(0, Ordering::SeqCst);
            }
            self.epoch.store(1, Ordering::SeqCst);
            return Some((1, true));
        }
        self.epoch.store(next, Ordering::SeqCst);
        Some((next, false))
    }
    fn epoch(&self) -> Option<u8> {
        Some(self.epoch.load(Ordering::SeqCst))
    }
    fn rebase_epoch(&self, floor: u8) -> Option<u8> {
        if self.rebase_refused.load(Ordering::SeqCst) {
            return None;
        }
        for s in self.map.iter() {
            let v = s.load(Ordering::SeqCst);
            s.store(
                if v >= floor { v - floor + 1 } else { 0 },
                Ordering::SeqCst,
            );
        }
        let cur = self.epoch.load(Ordering::SeqCst);
        let next = if cur >= floor { cur - floor + 1 } else { 1 };
        self.epoch.store(next, Ordering::SeqCst);
        Some(next)
    }
    fn note_stack_range(&self, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        let last = ((off + len - 1) >> 12).min(self.stack.len().saturating_sub(1));
        let mut fresh = false;
        for f in &self.stack[(off >> 12).min(last)..=last] {
            fresh |= !f.swap(true, Ordering::SeqCst);
        }
        if fresh {
            self.activity.lock().unwrap().completed += 1;
        }
    }
    fn stamp_activity(&self) -> StampActivity {
        *self.activity.lock().unwrap()
    }
}

impl StampedMemory {
    fn new(len: usize, c: Counters) -> Self {
        StampedMemory {
            bytes: vec![0u8; len],
            map: Arc::new((0..len.div_ceil(PAGE) + 1).map(|_| AtomicU8::new(0)).collect()),
            stack: Arc::new(
                (0..len.div_ceil(PAGE) + 1)
                    .map(|_| AtomicBool::new(false))
                    .collect(),
            ),
            epoch: Arc::new(AtomicU8::new(1)),
            activity: Arc::new(Mutex::new(StampActivity::default())),
            c,
        }
    }

    /// The stamp map lent without the memory, over the same
    /// atomics, as the engine lends its tracker.
    fn lent(&self) -> LentStampMap {
        LentStampMap {
            map: self.map.clone(),
            stack: self.stack.clone(),
            epoch: self.epoch.clone(),
            activity: self.activity.clone(),
            complete_on_scan: Arc::new(AtomicU32::new(0)),
            panic_on_scan: Arc::new(AtomicBool::new(false)),
            scans: Arc::new(AtomicU32::new(0)),
            block_on_scan: None,
            rebase_refused: Arc::new(AtomicBool::new(false)),
        }
    }

    /// A GUEST store: change the bytes and stamp the page, exactly as guest execution does.
    /// The landing completes in the shared accounting, as the
    /// engine's trap completes its own.
    fn guest_store(&mut self, off: usize, value: u8) {
        self.bytes[off] = value;
        self.map[off >> 12].store(self.epoch.load(Ordering::SeqCst), Ordering::SeqCst);
        self.activity.lock().unwrap().completed += 1;
    }
}

impl GuestMemory for StampedMemory {
    fn len(&self) -> usize {
        self.bytes.len()
    }
    fn note_stack_range(&self, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        let shift = DIRTY_SHIFT;
        let last = ((off + len - 1) >> shift).min(self.stack.len().saturating_sub(1));
        let mut fresh = false;
        for f in &self.stack[(off >> shift).min(last)..=last] {
            fresh |= !f.swap(true, Ordering::SeqCst);
        }
        if fresh {
            self.activity.lock().unwrap().completed += 1;
        }
    }
    fn read(&self, off: usize, buf: &mut [u8]) {
        self.c.reads.set(self.c.reads.get() + 1);
        self.c
            .bytes_read
            .set(self.c.bytes_read.get() + buf.len() as u64);
        buf.copy_from_slice(&self.bytes[off..off + buf.len()]);
    }
    fn write(&mut self, off: usize, bytes: &[u8]) {
        self.bytes[off..off + bytes.len()].copy_from_slice(bytes);
    }
    fn borrow(&self, off: usize, len: usize) -> Option<&[u8]> {
        self.c.borrows.set(self.c.borrows.get() + 1);
        self.bytes.get(off..off.checked_add(len)?)
    }
    fn dirty_runs_since(
        &self,
        off: usize,
        len: usize,
        stamp: u8,
        out: &mut Vec<(usize, usize)>,
    ) -> Option<()> {
        self.c.runs_scans.set(self.c.runs_scans.get() + 1);
        if len == 0 {
            return Some(());
        }
        let first = off >> 12;
        let last = (off + len - 1) >> 12;
        if last >= self.map.len() {
            return None;
        }
        let overhang = first > 0
            && (self.stack[first - 1].load(Ordering::SeqCst)
                || self.map[first - 1].load(Ordering::SeqCst) >= stamp);
        let mut run: Option<(usize, usize)> = None;
        for page in first..=last {
            let dirty = self.stack[page].load(Ordering::SeqCst)
                || self.map[page].load(Ordering::SeqCst) >= stamp
                || (page == first && overhang);
            if !dirty {
                if let Some(r) = run.take() {
                    out.push(r);
                }
                continue;
            }
            let start = (page << 12).max(off) - off;
            let end = ((page << 12) + PAGE).min(off + len) - off;
            match run.as_mut() {
                Some(r) => r.1 = end,
                None => run = Some((start, end)),
            }
        }
        if let Some(r) = run {
            out.push(r);
        }
        Some(())
    }
    fn dirty_since(&self, off: usize, len: usize, stamp: u8) -> Option<bool> {
        self.c.dirty_scans.set(self.c.dirty_scans.get() + 1);
        if len == 0 {
            return Some(false);
        }
        // One page below too - see `GuestMemory::dirty_since`'s overhang note.
        let first = (off >> 12).saturating_sub(1);
        let last = ((off + len - 1) >> 12).min(self.map.len() - 1).max(first);
        Some(
            self.map[first..=last]
                .iter()
                .zip(&self.stack[first..=last])
                .any(|(s, stack)| {
                    stack.load(Ordering::SeqCst) || s.load(Ordering::SeqCst) >= stamp
                }),
        )
    }
    fn protect_range(&self, off: usize, len: usize) {
        self.c.protects.set(self.c.protects.get() + 1);
        self.c.protect_ranges.borrow_mut().push((off, len));
    }
    fn dirty_epoch(&self) -> Option<u8> {
        Some(self.epoch.load(Ordering::SeqCst))
    }
    fn stamp_activity_range(&self, _off: usize, _len: usize) -> StampActivity {
        self.c.activity_reads.set(self.c.activity_reads.get() + 1);
        *self.activity.lock().unwrap()
    }
    fn rebase_dirty_epoch(&self, floor: u8) -> Option<u8> {
        for s in self.map.iter() {
            let v = s.load(Ordering::SeqCst);
            s.store(
                if v >= floor { v - floor + 1 } else { 0 },
                Ordering::SeqCst,
            );
        }
        let cur = self.epoch.load(Ordering::SeqCst);
        let next = if cur >= floor { cur - floor + 1 } else { 1 };
        self.epoch.store(next, Ordering::SeqCst);
        Some(next)
    }
    fn stamp_map(&self) -> Option<Arc<dyn StampMap + Send + Sync>> {
        Some(Arc::new(self.lent()))
    }
    fn bump_dirty_epoch(&self) -> Option<(u8, bool)> {
        self.c.bumps.set(self.c.bumps.get() + 1);
        let next = self.epoch.load(Ordering::SeqCst).wrapping_add(1);
        if next == 0 || next == u8::MAX {
            self.c.wraps.set(self.c.wraps.get() + 1);
            for s in self.map.iter() {
                s.store(0, Ordering::SeqCst);
            }
            self.epoch.store(1, Ordering::SeqCst);
            return Some((1, true));
        }
        self.epoch.store(next, Ordering::SeqCst);
        Some((next, false))
    }
}

fn ctx_over<'a>(
    regs: &'a mut [u32; REG_COUNT],
    vfp: &'a mut [u32; VFP_ARG_COUNT],
    mem: &'a mut StampedMemory,
) -> GuestCtx<'a> {
    GuestCtx::new(regs, vfp, mem, 0)
}

fn ctx_over_base<'a>(
    regs: &'a mut [u32; REG_COUNT],
    vfp: &'a mut [u32; VFP_ARG_COUNT],
    mem: &'a mut StampedMemory,
    base: u32,
) -> GuestCtx<'a> {
    GuestCtx::new(regs, vfp, mem, base)
}

/// A SPARSE DRAW READS THE ROWS IT REFERENCES AND NOTHING ELSE, AND DRAWS THE SAME.
///
/// Five indices spanning 4,000 rows of a 4-byte stream: the window read would take 16 KB
/// for four distinct rows. Compacted, the draw's vertex buffer is those four rows in
/// ascending guest order, the indices name them, and every index still lands on the row
/// it named in the guest - which is the whole claim, and the reason this is a cost change
/// and not a picture change. A dense draw (every row used) stays a window: `gather` is
/// `None` and the indices are rebased exactly as before.
#[test]
fn a_sparse_draw_is_compacted_to_the_rows_it_references() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    // Row v of the stream (page 12, stride 4) holds v as a little-endian u32.
    let v0 = 12 * PAGE as u32;
    for v in 0..4096u32 {
        mem.bytes[12 * PAGE + v as usize * 4..][..4].copy_from_slice(&v.to_le_bytes());
    }
    // u16 indices at page 10.
    let i0 = 10 * PAGE as u32;
    let sparse = [5u16, 3000, 5, 4000, 3001];
    for (k, i) in sparse.iter().enumerate() {
        mem.bytes[10 * PAGE + k * 2..][..2].copy_from_slice(&i.to_le_bytes());
    }
    let streams = [VertexStreamInfo {
        stride: 4,
        column: 4,
        per_instance: false,
    }];
    let base = [0u32];
    let (idx, rows) = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        let idx = snaps.get_or_read_indices(&ctx, i0, sparse.len() * 2, 2);
        let rows = snaps.read_draw_vertices(
            &ctx,
            &idx,
            true,
            &streams,
            &[v0],
            &base,
            &RowLayout::columns(&streams, &base),
            4,
        );
        (idx, rows)
    };
    assert_eq!(
        idx.gather.as_deref(),
        Some(&[5u32, 3000, 3001, 4000][..]),
        "sorted unique rows"
    );
    assert_eq!((idx.first_vertex, idx.vertex_count), (0, 4));
    let rewritten: Vec<u16> = idx
        .bytes
        .chunks(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(
        rewritten,
        [0, 1, 0, 3, 2],
        "each index names its row's compact position"
    );
    assert_eq!(rows.len(), 16, "four rows of four bytes");
    for (k, i) in rewritten.iter().enumerate() {
        let row = u32::from_le_bytes(rows[*i as usize * 4..][..4].try_into().unwrap());
        assert_eq!(
            row, sparse[k] as u32,
            "index {k} still lands on guest row {}",
            sparse[k]
        );
    }
    // The same five rows named densely (0..5) is a window, not a compaction.
    let dense = [0u16, 1, 2, 3, 4];
    for (k, i) in dense.iter().enumerate() {
        mem.bytes[11 * PAGE + k * 2..][..2].copy_from_slice(&i.to_le_bytes());
    }
    let idx = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read_indices(&ctx, 11 * PAGE as u32, dense.len() * 2, 2)
    };
    assert!(idx.gather.is_none(), "a dense draw keeps its window");
    assert_eq!((idx.first_vertex, idx.vertex_count), (0, 5));
}

/// `sceGxmDrawInstanced` on the shape a baseball title's crowd has: a four-row quad
/// (per-vertex stream, u32 rows holding the row number), an index buffer whose first
/// `indexWrap` = 6 entries are the quad and whose remaining entries are stale, and a
/// per-instance stream of u16 rows. Three instances: 18 indices. The expansion is one
/// row per (instance, vertex) - instance k's rows carry per-instance row k and the quad's
/// own rows - and the stale indices are never read.
#[test]
fn an_instanced_draw_expands_one_row_per_instance_and_vertex() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let v0 = 12 * PAGE as u32;
    for v in 0..4u32 {
        mem.bytes[12 * PAGE + v as usize * 4..][..4].copy_from_slice(&(100 + v).to_le_bytes());
    }
    // Per-instance rows at page 13: 7000 + k.
    let p0 = 13 * PAGE as u32;
    for k in 0..3u16 {
        mem.bytes[13 * PAGE + k as usize * 2..][..2].copy_from_slice(&(7000 + k).to_le_bytes());
    }
    // Indices at page 10: the quad, then stale entries that would index far past it.
    let i0 = 10 * PAGE as u32;
    let raw = [
        0u16, 1, 2, 2, 3, 0, 0, 500, 9, 124, 0, 587, 3, 3, 700, 0, 12, 99,
    ];
    for (k, i) in raw.iter().enumerate() {
        mem.bytes[10 * PAGE + k * 2..][..2].copy_from_slice(&i.to_le_bytes());
    }
    let streams = [
        VertexStreamInfo {
            stride: 4,
            column: 4,
            per_instance: false,
        },
        VertexStreamInfo {
            stride: 2,
            column: 2,
            per_instance: true,
        },
    ];
    let base = [0u32, 4];
    let (idx, rows) = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps
            .read_instanced_draw(
                &ctx,
                i0,
                raw.len() * 2,
                2,
                6,
                &streams,
                &[v0, p0],
                &RowLayout::columns(&streams, &base),
                6,
            )
            .expect("twelve indices at a wrap of six is an instanced draw")
    };
    assert_eq!(idx.vertex_count, 12, "3 instances x 4 quad rows");
    assert_eq!(rows.len(), 12 * 6);
    let rewritten: Vec<u16> = idx
        .bytes
        .chunks(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(
        rewritten,
        [0, 1, 2, 2, 3, 0, 4, 5, 6, 6, 7, 4, 8, 9, 10, 10, 11, 8],
        "the wrapped quad, offset by four rows per instance"
    );
    for k in 0..3usize {
        for v in 0..4usize {
            let r = &rows[(k * 4 + v) * 6..][..6];
            assert_eq!(
                u32::from_le_bytes(r[..4].try_into().unwrap()),
                100 + v as u32,
                "instance {k} vertex {v} quad row"
            );
            assert_eq!(
                u16::from_le_bytes([r[4], r[5]]),
                7000 + k as u16,
                "instance {k} vertex {v} per-instance row"
            );
        }
    }
    // A wrap of 0, or no more indices than one wrap, is not an instanced draw.
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    assert!(
        snaps
            .read_instanced_draw(
                &ctx,
                i0,
                raw.len() * 2,
                2,
                0,
                &streams,
                &[v0, p0],
                &RowLayout::columns(&streams, &base),
                6
            )
            .is_none()
    );
    assert!(
        snaps
            .read_instanced_draw(
                &ctx,
                i0,
                6 * 2,
                2,
                6,
                &streams,
                &[v0, p0],
                &RowLayout::columns(&streams, &base),
                6
            )
            .is_none()
    );
}

/// A VERTEX BUFFER ON A GUEST STACK IS RE-READ AFTER A STORE THAT CARRIED NO MARK.
///
/// SP-relative stores are left unmarked and the host registers the stacks with
/// the map instead (`GuestStacks`). So: bytes changed WITHOUT a stamp, as such a store does.
/// On a registered stack page the next scene's read must carry the new byte; the same
/// unstamped change on an ordinary page stays served from the snapshot - which is the
/// control that proves the first half is the stamping and not a cache that never hits.
#[test]
fn a_vertex_buffer_on_a_stack_is_reread_after_an_unmarked_store() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let stacks = GuestStacks::default();
    stacks.note(20 * PAGE as u32, 24 * PAGE as u32);
    let mut snaps = TextureSnapshots::with_stacks(stacks);
    let (on_stack, off_stack) = (21 * PAGE as u32 + 64, 30 * PAGE as u32 + 64);
    // Different contents, so the content index cannot share one buffer between them.
    mem.bytes[on_stack as usize..][..16].fill(7);
    mem.bytes[off_stack as usize..][..16].fill(8);
    let mut read = |snaps: &mut TextureSnapshots, mem: &mut StampedMemory, addr: u32| {
        snaps.begin_scene();
        let ctx = ctx_over(&mut regs, &mut vfp, mem);
        let v = snaps.get_or_read_vertices(&ctx, addr, 16);
        snaps.end_scene_for_test();
        v[0]
    };
    for (a, v) in [(on_stack, 7), (off_stack, 8)] {
        assert_eq!(read(&mut snaps, &mut mem, a), v);
        assert_eq!(read(&mut snaps, &mut mem, a), v, "established");
    }
    // An unmarked store (no `guest_store`): bytes only.
    mem.bytes[on_stack as usize] = 9;
    mem.bytes[off_stack as usize] = 9;
    assert_eq!(
        read(&mut snaps, &mut mem, on_stack),
        9,
        "a stack page reads as stored-into every scene"
    );
    assert_eq!(
        read(&mut snaps, &mut mem, off_stack),
        8,
        "an unstamped ordinary page is served from the snapshot - so the line above is the stamping"
    );
}

/// The stack list keeps ranges sorted and merges any that overlap or touch, so a title that
/// spawns a callback (a fresh stack each time) every frame does not grow the offer.
#[test]
fn guest_stacks_coalesce_touching_ranges() {
    let s = GuestStacks::default();
    s.note(0x3000, 0x4000);
    s.note(0x1000, 0x2000);
    s.note(0x2000, 0x3000); // touches both: one range
    s.note(0x8000, 0x9000);
    s.note(0x8800, 0x8900); // inside
    s.note(0x5000, 0x5000); // empty
    assert_eq!(s.snapshot(), vec![(0x1000, 0x4000), (0x8000, 0x9000)]);
}

/// Offering the same stacks at every epoch arm is no landing:
/// only the first registration moves the activity accounting,
/// so an arm cannot decline a proof it overlaps, and the stack
/// pages still read dirty at every later epoch.
#[test]
fn repeat_stack_offers_are_no_landing() {
    let mem = StampedMemory::new(64 * PAGE, Counters::default());
    let lent = mem.lent();
    let (stamp, _) = lent.bump_epoch().expect("epoch");
    lent.note_stack_range(20 * PAGE, 4 * PAGE);
    let after_first = lent.stamp_activity();
    assert_eq!(after_first.completed, 1);
    for _ in 0..13 {
        let (stamp, _) = lent.bump_epoch().expect("epoch");
        lent.note_stack_range(20 * PAGE, 4 * PAGE);
        assert_eq!(lent.dirty_since(21 * PAGE, PAGE, stamp), Some(true));
        assert_eq!(lent.dirty_since(30 * PAGE, PAGE, stamp), Some(false));
    }
    assert_eq!(lent.stamp_activity(), after_first);
    assert_eq!(lent.dirty_since(21 * PAGE, PAGE, stamp), Some(true));
}

/// THE GATHER MEMO FILES ON THE SECOND SIGHTING, ANSWERS ON THE THIRD, AND A GUEST
/// STORE INTO ANY STREAM UNFILES IT.
///
/// Frame one gathers and interns (a miss: nothing filed). Frame two gathers again, the
/// intern hits, and the memo is filed with this scene's stamps. Frame three hands back
/// the SAME buffer without gathering. A store into the second stream then makes the memo
/// invalid and the fourth read is a fresh gather carrying the stored byte.
#[test]
fn the_gather_memo_answers_from_the_third_sighting_and_a_store_unfiles_it() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let (a0, a1) = (12 * PAGE as u32, 13 * PAGE as u32);
    for v in 0..64usize {
        for b in 0..4 {
            mem.bytes[12 * PAGE + v * 4 + b] = (0x10 + v * 4 + b) as u8;
        }
        for b in 0..2 {
            mem.bytes[13 * PAGE + v * 2 + b] = (0xa0 + v * 2 + b) as u8;
        }
    }
    let streams = [
        VertexStreamInfo {
            stride: 4,
            column: 4,
            per_instance: false,
        },
        VertexStreamInfo {
            stride: 2,
            column: 2,
            per_instance: false,
        },
    ];
    let base = [0u32, 4];
    let idx = DrawIndices {
        bytes: Arc::from(&[][..]),
        first_vertex: 0,
        vertex_count: 64,
        gather: None,
    };
    let mut read = |snaps: &mut TextureSnapshots, mem: &mut StampedMemory| {
        snaps.begin_scene();
        let ctx = ctx_over(&mut regs, &mut vfp, mem);
        let v = snaps.read_draw_vertices(
            &ctx,
            &idx,
            false,
            &streams,
            &[a0, a1],
            &base,
            &RowLayout::columns(&streams, &base),
            6,
        );
        snaps.end_scene_for_test();
        v
    };
    let first = read(&mut snaps, &mut mem);
    assert_eq!(first.len(), 64 * 6);
    assert!(
        snaps.gather_memo.is_empty(),
        "a first sighting files nothing"
    );
    let second = read(&mut snaps, &mut mem);
    assert!(
        Arc::ptr_eq(&first, &second),
        "the intern hands back the held buffer"
    );
    assert_eq!(
        snaps.gather_memo.len(),
        1,
        "the second sighting files the memo"
    );
    // A byte changed BEHIND the dirty map (no store recorded): a gather would see it, the
    // memo trusts the map and must not - which is how the third read proves it never
    // gathered. (A real guest cannot write without the map seeing it; this is the probe.)
    mem.bytes[13 * PAGE + 10] = 0xEE;
    let third = read(&mut snaps, &mut mem);
    assert!(
        Arc::ptr_eq(&first, &third),
        "the third sighting is the memo's buffer, ungathered"
    );
    assert_ne!(third[5 * 6 + 4], 0xEE, "which the unrecorded byte proves");
    // Now the same store, RECORDED.
    mem.guest_store(13 * PAGE + 10, 0xEE);
    let fourth = read(&mut snaps, &mut mem);
    assert!(
        !Arc::ptr_eq(&first, &fourth),
        "a written stream is a fresh gather"
    );
    assert_eq!(fourth[5 * 6 + 4], 0xEE, "carrying the stored byte");
    assert_eq!(&fourth[..4], &first[..4], "and every untouched row");
}

/// The INSTANCED expansion memo, on the same terms as the gather memo above: nothing is
/// filed on a first sighting, the second files it, a third answers WITHOUT reading (proved
/// by a byte changed behind the dirty map), and a RECORDED store unfiles it.
///
/// The index words are in the proof as well as the streams, because `min`, the rows per
/// instance and the rebased index list are all functions of them - a memo that watched
/// only the streams would keep serving one wrap after the guest changed the quad.
#[test]
fn the_instanced_memo_answers_from_the_third_sighting_and_a_store_unfiles_it() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    // Index words at page 11, the per-vertex stream at 12, the per-instance one at 13.
    let (ia, a0, a1) = (11 * PAGE as u32, 12 * PAGE as u32, 13 * PAGE as u32);
    for (i, w) in [0u16, 1, 2, 2, 3, 0].iter().enumerate() {
        mem.bytes[11 * PAGE + i * 2..][..2].copy_from_slice(&w.to_le_bytes());
    }
    for v in 0..16usize {
        mem.bytes[12 * PAGE + v * 4..][..4].copy_from_slice(&[
            (0x10 + v) as u8,
            0x11,
            0x12,
            0x13,
        ]);
        mem.bytes[13 * PAGE + v * 2..][..2].copy_from_slice(&[(0xa0 + v) as u8, 0xa1]);
    }
    let streams = [
        VertexStreamInfo {
            stride: 4,
            column: 4,
            per_instance: false,
        },
        VertexStreamInfo {
            stride: 2,
            column: 2,
            per_instance: true,
        },
    ];
    let base = [0u32, 4];
    // Six indices a wrap, 18 in all, so three instances of a four-vertex quad.
    let mut read = |snaps: &mut TextureSnapshots, mem: &mut StampedMemory| {
        snaps.begin_scene();
        let ctx = ctx_over(&mut regs, &mut vfp, mem);
        let out = snaps
            .read_instanced_draw(
                &ctx,
                ia,
                36,
                2,
                6,
                &streams,
                &[a0, a1],
                &RowLayout::columns(&streams, &base),
                6,
            )
            .expect("three instances of a four-vertex quad expand");
        snaps.end_scene_for_test();
        out
    };
    let (i1, v1) = read(&mut snaps, &mut mem);
    assert_eq!(
        v1.len(),
        3 * 4 * 6,
        "three instances of four rows at stride 6"
    );
    assert_eq!(i1.vertex_count, 12);
    assert!(
        snaps.instanced_memo.is_empty(),
        "a first sighting files nothing"
    );
    let (_, v2) = read(&mut snaps, &mut mem);
    assert!(
        Arc::ptr_eq(&v1, &v2),
        "the intern hands back the held buffer"
    );
    assert_eq!(
        snaps.instanced_memo.len(),
        1,
        "the second sighting files the memo"
    );
    // A byte changed BEHIND the dirty map: an expansion would see it, the memo trusts the
    // map and must not - which is how the third read proves it never read anything.
    mem.bytes[13 * PAGE + 2] = 0xEE;
    let (_, v3) = read(&mut snaps, &mut mem);
    assert!(
        Arc::ptr_eq(&v1, &v3),
        "the third sighting is the memo's buffer, unexpanded"
    );
    assert_ne!(v3[4 * 6 + 4], 0xEE, "which the unrecorded byte proves");
    // Now the same store, RECORDED.
    mem.guest_store(13 * PAGE + 2, 0xEE);
    let (_, v4) = read(&mut snaps, &mut mem);
    assert!(
        !Arc::ptr_eq(&v1, &v4),
        "a written stream is a fresh expansion"
    );
    assert_eq!(
        v4[4 * 6 + 4],
        0xEE,
        "carrying the stored byte into instance 1"
    );
    assert_eq!(&v4[..4], &v1[..4], "and every untouched row");
    // ...and the INDEX words are in the proof too.
    let (_, v5) = read(&mut snaps, &mut mem);
    assert!(Arc::ptr_eq(&v4, &v5), "and it re-files");
    mem.guest_store(11 * PAGE + 2, 0x03);
    let (i6, _) = read(&mut snaps, &mut mem);
    assert_eq!(
        i6.vertex_count, 12,
        "the wrap still names four rows an instance"
    );
    assert!(
        snaps.instanced_memo.len() <= 1,
        "a stored index word unfiles the entry rather than leaving two"
    );
}

/// The instanced memo key carries the instance count: the
/// same index address and wrap at a different `indexCount`
/// expands to a different row count, so a filed expansion
/// must not answer it.
#[test]
fn the_instanced_memo_key_carries_the_instance_count() {
    let mut mem = StampedMemory::new(64 * PAGE, Counters::default());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let (ia, a0, a1) = (11 * PAGE as u32, 12 * PAGE as u32, 13 * PAGE as u32);
    for (i, w) in [0u16, 1, 2, 2, 3, 0].iter().enumerate() {
        mem.bytes[11 * PAGE + i * 2..][..2].copy_from_slice(&w.to_le_bytes());
    }
    for v in 0..16usize {
        mem.bytes[12 * PAGE + v * 4..][..4]
            .copy_from_slice(&[(0x10 + v) as u8, 0x11, 0x12, 0x13]);
        mem.bytes[13 * PAGE + v * 2..][..2].copy_from_slice(&[(0xa0 + v) as u8, 0xa1]);
    }
    let streams = [
        VertexStreamInfo {
            stride: 4,
            column: 4,
            per_instance: false,
        },
        VertexStreamInfo {
            stride: 2,
            column: 2,
            per_instance: true,
        },
    ];
    let base = [0u32, 4];
    let mut read = |snaps: &mut TextureSnapshots, mem: &mut StampedMemory, instances: usize| {
        snaps.begin_scene();
        let ctx = ctx_over(&mut regs, &mut vfp, mem);
        let out = snaps
            .read_instanced_draw(
                &ctx,
                ia,
                instances * 6 * 2,
                2,
                6,
                &streams,
                &[a0, a1],
                &RowLayout::columns(&streams, &base),
                6,
            )
            .expect("more indices than one wrap is an instanced draw");
        snaps.end_scene_for_test();
        out
    };
    // Two sightings at three instances file the memo.
    let _ = read(&mut snaps, &mut mem, 3);
    let (i3, v3) = read(&mut snaps, &mut mem, 3);
    assert_eq!((i3.vertex_count, v3.len()), (12, 12 * 6));
    assert_eq!(snaps.instanced_memo.len(), 1, "the memo is filed");
    let (i2, v2) = read(&mut snaps, &mut mem, 2);
    assert_eq!(
        (i2.vertex_count, v2.len()),
        (8, 8 * 6),
        "two instances expand to eight rows, not the filed twelve"
    );
    assert_eq!(v2[4 * 6 + 4], 0xa1, "instance 1 carries its own row");
    let (i4, v4) = read(&mut snaps, &mut mem, 4);
    assert_eq!(
        (i4.vertex_count, v4.len()),
        (16, 16 * 6),
        "four instances expand to sixteen rows, not the filed twelve"
    );
    assert_eq!(v4[12 * 6 + 4], 0xa3, "instance 3 carries its own row");
}

/// A PER-ATTRIBUTE row: a stream laid out `U8x3` at 0 then a `u16` pair at 3 - the layout
/// that makes a pipeline unbindable, because the second attribute sits at 3 modulo 4. Each
/// attribute gets its own 4-aligned slot, the guest's bytes land in it, and the byte the
/// widened `uint8x4` fetch reads past a 3-byte attribute is DEFINED (zero) rather than
/// whatever the reused scratch last held - every cache downstream hashes the whole row.
#[test]
fn a_per_attribute_row_puts_each_attribute_on_its_own_aligned_slot() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    // One stream, 8-byte rows: bytes 0..3 are the U8x3, bytes 3..7 the u16 pair.
    let a0 = 12 * PAGE as u32;
    for v in 0..4usize {
        for b in 0..8 {
            mem.bytes[12 * PAGE + v * 8 + b] = (0x10 * (v + 1) + b) as u8;
        }
    }
    // Two per-vertex streams so the draw actually GATHERS (a lone per-vertex stream binds
    // the guest's own buffer and is never laid out by us).
    let a1 = 13 * PAGE as u32;
    for v in 0..4usize {
        mem.bytes[13 * PAGE + v * 2] = (0xc0 + v) as u8;
        mem.bytes[13 * PAGE + v * 2 + 1] = 0xc9;
    }
    let streams = [
        VertexStreamInfo {
            stride: 8,
            column: 7,
            per_instance: false,
        },
        VertexStreamInfo {
            stride: 2,
            column: 2,
            per_instance: false,
        },
    ];
    // The row `set_vertex_program` builds for that: U8x3 at 0, the pair at 4, stream 1 at 8.
    let layout = RowLayout::new(vec![
        ScatterPiece {
            stream: 0,
            src: 0,
            dst: 0,
            len: 3,
        },
        ScatterPiece {
            stream: 0,
            src: 3,
            dst: 4,
            len: 4,
        },
        ScatterPiece {
            stream: 1,
            src: 0,
            dst: 8,
            len: 2,
        },
    ]);
    let _base = [0u32, 8];
    let stride = 12u32;
    // Dirty the scratch first, so a byte this scatter does not write is visibly stale.
    snaps.interleave_scratch = vec![0xEE; 4 * stride as usize];
    let rows = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.gather_into_scratch(&ctx, &streams, &[a0, a1], &layout, stride, 0, 4)
    };
    assert_eq!(rows.len(), 4 * 12);
    for v in 0..4usize {
        let r = &rows[v * 12..v * 12 + 12];
        let g = |b: usize| (0x10 * (v + 1) + b) as u8;
        assert_eq!(
            &r[0..3],
            &[g(0), g(1), g(2)],
            "the U8x3 at its own slot, row {v}"
        );
        assert_eq!(
            r[3], 0,
            "the byte a widened uint8x4 fetch reads past it is DEFINED"
        );
        assert_eq!(
            &r[4..8],
            &[g(3), g(4), g(5), g(6)],
            "the pair moved off offset 3, row {v}"
        );
        assert_eq!(
            &r[8..10],
            &[(0xc0 + v) as u8, 0xc9],
            "the second stream, row {v}"
        );
        assert_eq!(&r[10..12], &[0, 0], "and the tail pad is DEFINED too");
    }
}

/// A PER-INSTANCE stream whose attribute sits DEEP inside its row - golf's background
/// quad, which is a 4-vertex clip-space quad whose only colour comes from byte 64 of a
/// 68-byte per-instance record. The packed row is 20 bytes (a 16-byte position column and
/// a 4-byte colour slot), so the piece reads src 64 of a row the gather must read WHOLE.
///
/// It is a test because the failure is invisible: the colour lands on whatever the reused
/// scratch last held, which is a plausible colour that CHANGES between frames.
#[test]
fn a_per_instance_attribute_past_the_packed_row_is_still_read_from_its_own_record() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    // Stream 0: four 16-byte vertex rows. Stream 1: one 68-byte per-instance record whose
    // last four bytes are the colour.
    let (a0, a1) = (12 * PAGE as u32, 13 * PAGE as u32);
    for v in 0..4usize {
        for b in 0..16 {
            mem.bytes[12 * PAGE + v * 16 + b] = (0x10 * (v + 1) + b) as u8;
        }
    }
    for b in 0..68 {
        mem.bytes[13 * PAGE + b] = b as u8;
    }
    mem.bytes[13 * PAGE + 64..][..4].copy_from_slice(&[0x5d, 0x81, 0x4f, 0xff]);
    let streams = [
        VertexStreamInfo {
            stride: 16,
            column: 16,
            per_instance: false,
        },
        VertexStreamInfo {
            stride: 68,
            column: 68,
            per_instance: true,
        },
    ];
    let layout = RowLayout::new(vec![
        ScatterPiece {
            stream: 0,
            src: 0,
            dst: 0,
            len: 16,
        },
        ScatterPiece {
            stream: 1,
            src: 64,
            dst: 16,
            len: 4,
        },
    ]);
    let _base = [0u32, 16];
    let stride = 20u32;
    // Dirty the scratch, so a colour this scatter fails to write is visibly stale rather
    // than conveniently zero.
    snaps.interleave_scratch = vec![0xEE; 4 * stride as usize];
    let rows = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.gather_into_scratch(&ctx, &streams, &[a0, a1], &layout, stride, 0, 4)
    };
    assert_eq!(rows.len(), 4 * 20);
    for v in 0..4usize {
        let r = &rows[v * 20..v * 20 + 20];
        assert_eq!(r[0], (0x10 * (v + 1)) as u8, "the position column, row {v}");
        assert_eq!(
            &r[16..20],
            &[0x5d, 0x81, 0x4f, 0xff],
            "the per-instance record's own colour, row {v}"
        );
    }
}

/// The compacted gather coalesces nearby rows into one read and splits far ones - and
/// either way every row is the guest's, for a two-stream draw with a per-instance stream.
#[test]
fn a_compacted_gather_reads_runs_and_repeats_the_instance_row() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    // Stream 0: 4-byte rows at page 12 (row v = v); stream 1: a per-instance 2-byte row.
    let (a0, a1) = (12 * PAGE as u32, 13 * PAGE as u32);
    for v in 0..8192u32 {
        mem.bytes[12 * PAGE + v as usize * 4..][..4].copy_from_slice(&v.to_le_bytes());
    }
    mem.bytes[13 * PAGE..][..2].copy_from_slice(&[0xab, 0xcd]);
    let streams = [
        VertexStreamInfo {
            stride: 4,
            column: 4,
            per_instance: false,
        },
        VertexStreamInfo {
            stride: 2,
            column: 2,
            per_instance: true,
        },
    ];
    let base = [0u32, 4];
    // Rows 7 and 9 are one run (8 bytes apart); 5000 is a second read.
    let gather = [7u32, 9, 5000];
    let idx = DrawIndices {
        bytes: Arc::from(&[][..]),
        first_vertex: 0,
        vertex_count: 3,
        gather: Some(Arc::from(&gather[..])),
    };
    let rows = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.read_draw_vertices(
            &ctx,
            &idx,
            false,
            &streams,
            &[a0, a1],
            &base,
            &RowLayout::columns(&streams, &base),
            6,
        )
    };
    assert_eq!(rows.len(), 18);
    for (k, g) in gather.iter().enumerate() {
        assert_eq!(
            u32::from_le_bytes(rows[k * 6..][..4].try_into().unwrap()),
            *g,
            "row {k}"
        );
        assert_eq!(
            &rows[k * 6 + 4..k * 6 + 6],
            &[0xab, 0xcd],
            "instance row repeats into row {k}"
        );
    }
}

/// A RE-READ THAT TOUCHES ONLY THE DIRTY PAGES MUST ANSWER WHAT A FULL RE-READ WOULD.
///
/// `get_or_read` now asks the engine WHICH pages of a texture were stored into and reads
/// only those, because a browser census found 7.1% of the pages of a re-read range dirty
/// (under 2% for the large ones) - the rest of every such read was re-establishing bytes
/// the map already knew. That is only admissible if the answer is identical, so this
/// checks the three outcomes that matter on a multi-page texture:
///
/// - a page written with the SAME bytes: unchanged, and the caller keeps the buffer
///   IDENTITY its decode and upload caches are keyed on;
/// - a page written with different bytes: the new contents, with every untouched page
///   carried over exactly;
/// - nothing written at all: the existing stamps shortcut, with no read.
#[test]
fn a_dirty_page_reread_answers_what_a_full_reread_would() {
    let c = Counters::default();
    // Three pages, so there is something to leave alone.
    let len = 3 * PAGE;
    let mut mem = StampedMemory::new(len + PAGE, c.clone());
    for (i, b) in mem.bytes.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    let mut regs = [0u32; REG_COUNT];
    let mut vfp = [0u32; VFP_ARG_COUNT];
    let mut snaps = TextureSnapshots::new();

    // Scene 1: establish the texture.
    let first = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read(&ctx, 0, len)
    };
    assert_eq!(first.len(), len);

    // Scene 2: the guest rewrites ONE page with the bytes it already held.
    snaps.begin_scene();
    snaps.end_scene_for_test();
    let same = mem.bytes[PAGE];
    mem.guest_store(PAGE, same);
    let second = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read(&ctx, 0, len)
    };
    assert!(
        Arc::ptr_eq(&first, &second),
        "a page rewritten with the same bytes must not produce a new buffer - every \
         decode and upload cache downstream is keyed on this identity"
    );

    // Scene 3: the guest changes one byte of the middle page.
    snaps.begin_scene();
    snaps.end_scene_for_test();
    mem.guest_store(PAGE + 7, 0xAB);
    let compared = snaps.insert_compared_bytes;
    let third = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read(&ctx, 0, len)
    };
    assert_eq!(
        snaps.insert_compared_bytes - compared,
        0,
        "the dirty-run compare already proved the change; its insert re-scans nothing"
    );
    assert!(
        !Arc::ptr_eq(&first, &third),
        "changed bytes are a new buffer"
    );
    assert_eq!(third[PAGE + 7], 0xAB, "the changed byte is the guest's");
    assert_eq!(
        &third[..PAGE],
        &mem.bytes[..PAGE],
        "the untouched page is carried over"
    );
    assert_eq!(
        &third[2 * PAGE..len],
        &mem.bytes[2 * PAGE..len],
        "and so is the page after it"
    );
    // The whole buffer is exactly guest memory, which is the only claim that matters.
    assert_eq!(&third[..], &mem.bytes[..len]);

    // Scene 4: nothing written. The stamps shortcut answers with no read at all.
    snaps.begin_scene();
    snaps.end_scene_for_test();
    let fourth = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read(&ctx, 0, len)
    };
    assert!(
        Arc::ptr_eq(&third, &fourth),
        "an untouched texture is the same buffer"
    );

    // Scene 5: every page dirty, one byte changed in the
    // last, so the dirty-run re-read declines and the whole
    // compare decides. On the baton no guest runs between
    // that compare and the establishment copy, so the
    // insert spends the verdict instead of re-scanning to
    // the difference the compare already found.
    snaps.begin_scene();
    snaps.end_scene_for_test();
    for page in 0..3 {
        let same = mem.bytes[page * PAGE];
        mem.guest_store(page * PAGE, same);
    }
    mem.guest_store(len - 1, 0xCD);
    let compared = snaps.insert_compared_bytes;
    let fifth = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read(&ctx, 0, len)
    };
    assert_eq!(fifth[len - 1], 0xCD);
    assert_eq!(
        snaps.insert_compared_bytes - compared,
        0,
        "the whole compare already proved the change; its insert re-scans nothing"
    );

    // Scene 6: the same shape under parallel resumes,
    // where a peer may store between the whole compare and
    // the copy - even back to the held bytes - so the
    // verdict is not spent and the insert compares whole.
    snaps.parallel_resumes_live = true;
    snaps.begin_scene();
    snaps.end_scene_for_test();
    for page in 0..3 {
        let same = mem.bytes[page * PAGE];
        mem.guest_store(page * PAGE, same);
    }
    mem.guest_store(len - 1, 0xEF);
    let compared = snaps.insert_compared_bytes;
    let sixth = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read(&ctx, 0, len)
    };
    assert_eq!(sixth[len - 1], 0xEF);
    assert_eq!(
        snaps.insert_compared_bytes - compared,
        len as u64,
        "under parallel resumes the insert still compares old against new"
    );
}

/// A dirty re-read over several runs compares them IN PLACE: one borrow of
/// the whole range, no per-run copy out of guest memory, and a copy only
/// when a run actually changed. Copying each run first to compare it was
/// the compare phase's traffic on a device log (8.7 ms over 777 entries
/// and 4 MB a present): allocation plus copy plus memcmp for bytes the
/// backing could lend.
#[test]
fn a_dirty_reread_compares_its_runs_in_place_with_one_borrow() {
    let c = Counters::default();
    // Five pages, so pages 1 and 3 dirty are two separate runs.
    let len = 5 * PAGE;
    let mut mem = StampedMemory::new(len + PAGE, c.clone());
    for (i, b) in mem.bytes.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    let mut regs = [0u32; REG_COUNT];
    let mut vfp = [0u32; VFP_ARG_COUNT];
    let mut snaps = TextureSnapshots::new();
    let first = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read(&ctx, 0, len)
    };

    // Both runs rewritten with the bytes they already held.
    snaps.begin_scene();
    snaps.end_scene_for_test();
    for page in [1, 3] {
        let same = mem.bytes[page * PAGE];
        mem.guest_store(page * PAGE, same);
    }
    let (borrows, reads) = (c.borrows.get(), c.reads.get());
    let second = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read(&ctx, 0, len)
    };
    assert!(Arc::ptr_eq(&first, &second), "same bytes, same buffer");
    assert_eq!(
        c.borrows.get() - borrows,
        1,
        "two runs are compared over one borrow of the range"
    );
    assert_eq!(c.reads.get(), reads, "nothing is copied out to compare");

    // One run changed: still one borrow, and the new buffer is guest
    // memory exactly, untouched pages included.
    snaps.begin_scene();
    snaps.end_scene_for_test();
    mem.guest_store(3 * PAGE + 7, 0xAB);
    let (borrows, reads) = (c.borrows.get(), c.reads.get());
    let third = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read(&ctx, 0, len)
    };
    assert!(!Arc::ptr_eq(&first, &third), "changed bytes, new buffer");
    assert_eq!(&third[..], &mem.bytes[..len]);
    assert_eq!(c.borrows.get() - borrows, 1);
    assert_eq!(c.reads.get(), reads, "the changed copy comes from the borrow");
}

/// A PROOF RE-ARMS ONLY THE PAGES THAT COULD HAVE BEEN DISARMED.
///
/// Arming is what makes a later guest store stamp its page: the first access
/// to an armed page stamps it and disarms it. So a clean scan proves every
/// page is still armed - an access would have stamped at or after the
/// recorded stamp - and re-arming the whole texture every scene is stores
/// over pages already in that state. A dirty re-read knows exactly which
/// pages may have been disarmed (the dirty runs) and re-arms only those.
/// Establishing a snapshot, and a range too dirty for the page re-read,
/// still arm the whole range: nothing there proves any page armed.
#[test]
fn a_proof_rearms_only_the_pages_that_could_have_been_disarmed() {
    let c = Counters::default();
    let (addr, len) = (8 * PAGE, 5 * PAGE);
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    for (i, b) in mem.bytes.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let mut read = |snaps: &mut TextureSnapshots, mem: &mut StampedMemory| {
        snaps.begin_scene();
        let ctx = ctx_over(&mut regs, &mut vfp, mem);
        snaps.get_or_read(&ctx, addr as u32, len)
    };
    let armed = |c: &Counters| std::mem::take(&mut *c.protect_ranges.borrow_mut());

    // Fresh: no stamp proves any page armed, so the whole range is armed.
    let first = read(&mut snaps, &mut mem);
    assert_eq!(armed(&c), [(addr, len)], "a fresh snapshot arms whole");

    // Clean: the scan proves no page was accessed, so all are still armed
    // and nothing is re-armed - yet the stamp still advances, which the
    // store after it proves by being seen.
    let again = read(&mut snaps, &mut mem);
    assert!(Arc::ptr_eq(&first, &again), "clean is the same buffer");
    assert_eq!(armed(&c), [], "a clean proof re-arms nothing");
    mem.guest_store(addr + 2 * PAGE + 7, 0xAB);

    // One dirty page, changed: only that page's run is re-armed.
    let changed = read(&mut snaps, &mut mem);
    assert_eq!(changed[2 * PAGE + 7], 0xAB, "the store after a clean proof is seen");
    assert_eq!(
        armed(&c),
        [(addr + 2 * PAGE, PAGE)],
        "a changed dirty page re-arms only its run"
    );

    // One dirty page, rewritten with the same bytes: same, and the
    // buffer identity is kept.
    let same = mem.bytes[addr + PAGE];
    mem.guest_store(addr + PAGE, same);
    let unchanged = read(&mut snaps, &mut mem);
    assert!(Arc::ptr_eq(&changed, &unchanged), "same bytes, same buffer");
    assert_eq!(
        armed(&c),
        [(addr + PAGE, PAGE)],
        "an unchanged dirty page re-arms only its run"
    );

    // Four of five pages dirty is past the page re-read's limit: the
    // whole range is re-established and armed whole.
    for page in 0..4 {
        mem.guest_store(addr + page * PAGE + 3, 0xCD);
    }
    let whole = read(&mut snaps, &mut mem);
    assert_eq!(&whole[..], &mem.bytes[addr..addr + len]);
    assert_eq!(armed(&c), [(addr, len)], "a mostly-dirty range arms whole");
}

/// THE REGRESSION THIS EXISTS FOR: one epoch per SCENE, not one per snapshot.
///
/// The epoch is a single byte compared with `>=`, so it cannot wrap silently - a wrap zeroes
/// the whole map and invalidates every stamp taken before it. Advancing it once per
/// re-stamped texture spent all 254 usable values in HALF A FRAME of a real race (572
/// re-stamps a frame), so no stamp ever survived to prove anything and every texture fell
/// through to the full byte compare. The mechanism was, in effect, off.
#[test]
fn the_epoch_advances_once_per_scene_not_once_per_snapshot() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(400 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);

    // 300 distinct textures a scene, over 4 scenes. Under the old rule that is 1,200
    // epoch values against the 254 that exist, so the map would be wiped four times over.
    for _scene in 0..4 {
        snaps.begin_scene();
        for t in 0..300u32 {
            snaps.get_or_read(&ctx, t * PAGE as u32, 64);
        }
    }
    assert_eq!(c.bumps.get(), 4, "one epoch per scene, four scenes");
    assert_eq!(
        c.wraps.get(),
        0,
        "254 values must comfortably outlast four scenes"
    );
}

/// An unchanged texture must be proved unchanged WITHOUT its bytes being compared, and the
/// caller must get back the very same buffer.
///
/// Buffer IDENTITY is not incidental: the renderer's decode and upload caches are keyed on
/// it, so handing back an equal-but-different `Arc` re-decodes and re-uploads a texture that
/// did not change.
#[test]
fn an_untouched_texture_is_proved_clean_without_a_compare() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);

    snaps.begin_scene();
    let first = snaps.get_or_read(&ctx, 8 * PAGE as u32, 2048);
    let after_read = c.borrows.get();

    // Three more scenes with no guest store at all.
    for _ in 0..3 {
        snaps.begin_scene();
        let again = snaps.get_or_read(&ctx, 8 * PAGE as u32, 2048);
        assert!(
            Arc::ptr_eq(&first, &again),
            "an unchanged texture must be the SAME buffer"
        );
    }
    assert_eq!(
        c.borrows.get(),
        after_read,
        "the stamps must prove it clean - borrowing the bytes again IS the compare"
    );
}

/// And the shortcut must never hide a real change: a guest store into the texture's page
/// has to produce fresh bytes on the next scene.
///
/// This is the half that makes the test above meaningful. An implementation that always
/// answered "clean" would pass the first test perfectly and serve stale pixels forever.
#[test]
fn a_guest_store_is_never_missed() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();

    let addr = 8 * PAGE as u32;
    let first = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        snaps.get_or_read(&ctx, addr, 2048)
    };
    assert_eq!(first[7], 0);

    // The guest writes one byte of it, stamping its page with the current epoch.
    mem.guest_store(8 * PAGE + 7, 0xAB);

    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    snaps.begin_scene();
    let again = snaps.get_or_read(&ctx, addr, 2048);
    assert!(
        !Arc::ptr_eq(&first, &again),
        "a written texture must be re-read"
    );
    assert_eq!(again[7], 0xAB, "and it must carry the new byte");

    // Having been re-read, it must go back to being provably clean rather than paying the
    // compare for ever after.
    let settled = c.borrows.get();
    for _ in 0..3 {
        snaps.begin_scene();
        let stable = snaps.get_or_read(&ctx, addr, 2048);
        assert!(Arc::ptr_eq(&again, &stable));
    }
    assert_eq!(
        c.borrows.get(),
        settled,
        "it must re-stamp clean after the re-read"
    );
}

/// Static geometry must be read ONCE and then proved unchanged, handing back the same buffer.
#[test]
fn static_vertices_are_read_once_and_then_proved_clean() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    let addr = 12 * PAGE as u32;

    snaps.begin_scene();
    let first = snaps.get_or_read_vertices(&ctx, addr, 4096);
    assert_eq!(first.len(), 4096);

    // Fifty draws across five scenes from the same untouched mesh.
    for _ in 0..5 {
        snaps.begin_scene();
        for _ in 0..10 {
            let again = snaps.get_or_read_vertices(&ctx, addr, 4096);
            assert!(
                Arc::ptr_eq(&first, &again),
                "static geometry must be the SAME buffer"
            );
        }
    }
}

/// THE PROPERTY THAT DIFFERS FROM TEXTURES: geometry rewritten WITHIN a scene must be
/// seen, on the very next draw.
///
/// A texture bound by many draws is compared once a scene, on the argument that a title does
/// not rewrite a texture while drawing with it. Writing vertices and drawing them repeatedly
/// inside one scene is exactly how dynamic geometry works, so the vertex path deliberately
/// takes no once-a-scene shortcut. If it ever did, UI text and particles would render one
/// draw stale and the symptom would be geometry a frame behind itself.
/// THE MULTI-STREAM GATHER, PINNED AGAINST THE THREE THINGS ITS REWRITE RELIES ON.
///
/// `gather_into_scratch` no longer zeroes the whole interleaved buffer before scattering
/// into it, on the ground that the streams TILE the packed row and `read_into` defines
/// every source byte. That is the largest single item in the capture (4.5 ms/frame,
/// 53% of `record_draw`, on a retail sports title), and getting it wrong shows up as
/// GARBAGE GEOMETRY from a previous draw rather than as an error - so the properties are
/// asserted rather than argued:
///
///   1. two per-vertex streams interleave into the packed row in `stream_base` order;
///   2. a PER-INSTANCE stream repeats its row 0 into every vertex;
///   3. a stream whose guest buffer runs SHORT contributes ZEROS past the end - and does
///      so over a REUSED scratch that is still holding a longer previous draw's bytes,
///      which is exactly the case a missing fill would leak.
#[test]
fn the_multi_stream_gather_tiles_the_packed_row_and_zero_fills_a_short_stream() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    // Stream 0: 4 bytes a vertex, at page 12. Stream 1: 2 bytes a vertex, at page 13.
    let (a0, a1) = (12 * PAGE as u32, 13 * PAGE as u32);
    for v in 0..8usize {
        for b in 0..4 {
            mem.bytes[12 * PAGE + v * 4 + b] = (0x10 + v * 4 + b) as u8;
        }
        for b in 0..2 {
            mem.bytes[13 * PAGE + v * 2 + b] = (0xa0 + v * 2 + b) as u8;
        }
    }
    let streams = [
        VertexStreamInfo {
            stride: 4,
            column: 4,
            per_instance: false,
        },
        VertexStreamInfo {
            stride: 2,
            column: 2,
            per_instance: false,
        },
    ];
    let base = [0u32, 4];
    // A LONG draw first, so the scratch is left holding its bytes for the short one below.
    let long = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.gather_into_scratch(
            &ctx,
            &streams,
            &[a0, a1],
            &RowLayout::columns(&streams, &base),
            6,
            0,
            8,
        )
    };
    assert_eq!(long.len(), 48);
    let expected = long.clone();
    for v in 0..8usize {
        assert_eq!(
            &long[v * 6..v * 6 + 4],
            &mem.bytes[12 * PAGE + v * 4..][..4],
            "row {v} stream 0"
        );
        assert_eq!(
            &long[v * 6 + 4..v * 6 + 6],
            &mem.bytes[13 * PAGE + v * 2..][..2],
            "row {v} stream 1"
        );
    }
    snaps.interleave_scratch = long;

    // PER-INSTANCE: stream 1 now steps by instance, so every vertex reads its row 0.
    let per_instance = [
        VertexStreamInfo {
            stride: 4,
            column: 4,
            per_instance: false,
        },
        VertexStreamInfo {
            stride: 2,
            column: 2,
            per_instance: true,
        },
    ];
    let inst = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.gather_into_scratch(
            &ctx,
            &per_instance,
            &[a0, a1],
            &RowLayout::columns(&per_instance, &base),
            6,
            0,
            4,
        )
    };
    for v in 0..4usize {
        assert_eq!(
            &inst[v * 6 + 4..v * 6 + 6],
            &mem.bytes[13 * PAGE..][..2],
            "row {v} is instance 0"
        );
    }
    snaps.interleave_scratch = inst;

    // SHORT: stream 1 is bound past the end of guest memory, so its column must read as
    // zeros for every row - not as whatever the two longer draws above left in the scratch.
    let past_end = mem.bytes.len() as u32;
    let short = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.gather_into_scratch(
            &ctx,
            &streams,
            &[a0, past_end],
            &RowLayout::columns(&streams, &base),
            6,
            0,
            4,
        )
    };
    for v in 0..4usize {
        assert_eq!(
            &short[v * 6..v * 6 + 4],
            &mem.bytes[12 * PAGE + v * 4..][..4],
            "row {v} stream 0"
        );
        assert_eq!(
            &short[v * 6 + 4..v * 6 + 6],
            &[0, 0],
            "row {v}: an unreadable stream must contribute ZEROS, not the last draw's bytes"
        );
    }
    snaps.interleave_scratch = short;

    // AND THE MERGED READ AGREES WITH THE SEPARATE ONE.
    //
    // The three draws above are a PAGE apart, so `gather_span` declines them and they
    // exercise the per-stream path. A title that rebuilds its geometry into a rotating
    // arena writes its streams back to back, which is the case the merge exists for - so
    // the same two streams are laid out adjacently here and asserted to produce the same
    // interleaving. Without this the merge could be silently dead, or silently wrong.
    let adj0 = 20 * PAGE as u32;
    let adj1 = adj0 + 8 * 4; // immediately after stream 0's eight 4-byte rows
    for v in 0..8usize {
        for b in 0..4 {
            mem.bytes[20 * PAGE + v * 4 + b] = (0x10 + v * 4 + b) as u8;
        }
        for b in 0..2 {
            mem.bytes[20 * PAGE + 32 + v * 2 + b] = (0xa0 + v * 2 + b) as u8;
        }
    }
    assert_eq!(
        snaps.gather_span(
            &ctx_over(&mut regs, &mut vfp, &mut mem),
            &streams,
            &[adj0, adj1],
            0,
            8
        ),
        Some((adj0, 48)),
        "adjacent streams are exactly the case the merged read is for"
    );
    let merged = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.gather_into_scratch(
            &ctx,
            &streams,
            &[adj0, adj1],
            &RowLayout::columns(&streams, &base),
            6,
            0,
            8,
        )
    };
    assert_eq!(
        merged, expected,
        "one read of the union must interleave exactly as two reads do"
    );
}

#[test]
fn vertices_rewritten_within_one_scene_are_seen_immediately() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 12 * PAGE as u32;

    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        let v = snaps.get_or_read_vertices(&ctx, addr, 1024);
        assert_eq!(v[5], 0);
    }
    // NO new scene - the guest writes and draws again, as dynamic geometry does.
    for round in 1..=4u8 {
        mem.guest_store(12 * PAGE + 5, round);
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        let v = snaps.get_or_read_vertices(&ctx, addr, 1024);
        assert_eq!(
            v[5], round,
            "a mid-scene rewrite must be visible to the next draw"
        );
    }
}

/// A rewrite that lands on IDENTICAL bytes must hand back the same buffer, not an equal one.
///
/// A title that rebuilds a buffer every frame from unchanged inputs is common, and the
/// renderer's packed-vertex cache keys on this buffer's identity - so a fresh `Arc` there
/// would miss a cache holding the byte-for-byte same geometry.
#[test]
fn an_identical_rewrite_keeps_the_same_buffer() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 12 * PAGE as u32;

    let first = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        snaps.get_or_read_vertices(&ctx, addr, 1024)
    };
    // Rewrite the SAME value: the dirty map says "touched", the bytes say "identical".
    mem.guest_store(12 * PAGE + 5, 0);
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    snaps.begin_scene();
    let again = snaps.get_or_read_vertices(&ctx, addr, 1024);
    assert!(
        Arc::ptr_eq(&first, &again),
        "identical bytes must keep the same buffer"
    );
}

/// AN UNCHANGED PALETTED TEXTURE MUST KEEP ONE EXPANSION AND ONE IDENTITY.
///
/// A P8 texture is expanded through its palette into an ordinary RGBA8 image before
/// anything downstream sees it, and that buffer is host-built, so it cannot inherit the
/// snapshot layer's identity. It used to MINT a fresh one on every decode - which is a
/// cache key that changes when nothing has: measured on this title's menu, 20 textures
/// re-expanded and re-uploaded every frame over bytes the snapshot layer had just proved
/// unchanged.
///
/// The three properties, all here because they are one mechanism: unchanged indices and an
/// unchanged palette keep the SAME buffer and the same id; a rewritten PALETTE is different
/// texels and must produce a new one; and rewritten INDICES must too.
#[test]
fn an_unchanged_paletted_texture_keeps_its_expansion() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    // A 4x4 P8 image (16 indices) and its 256-entry table, in separate pages.
    let (tex, pal) = (12 * PAGE as u32, 13 * PAGE as u32);
    for i in 0..16usize {
        mem.guest_store(tex as usize + i, (i % 4) as u8);
    }
    for e in 0..4usize {
        for (b, v) in [(0u8, 10u8), (1, 20), (2, 30), (3, 255)] {
            mem.guest_store(pal as usize + e * 4 + b as usize, v.wrapping_add(e as u8));
        }
    }
    // LINEAR (tex_type 3), 4x4, data at `tex`, palette in word 3 as the 64-byte-aligned
    // field vitasdk declares. The exact format is handed in, which is what the runtime does
    // whenever the guest's own `sceGxmTextureInitP8` call was seen.
    let words = [0u32, (3 << 29) | (3 << 12) | 3, tex, pal >> 6];
    let binding = TextureBinding {
        unit: 0,
        addr: 0x1000,
        words,
        from_precomputed: false,
    };
    let fmt = Some(crate::software_rasterizer::P8 << 24);

    let decode = |snaps: &mut TextureSnapshots,
                  mem: &mut StampedMemory,
                  regs: &mut [u32; REG_COUNT],
                  vfp: &mut [u32; VFP_ARG_COUNT]| {
        let ctx = ctx_over(regs, vfp, mem);
        snaps.begin_scene();
        decode_texture(&ctx, snaps, &binding, fmt, None, 0).expect("a P8 texture decodes")
    };

    let first = decode(&mut snaps, &mut mem, &mut regs, &mut vfp);
    let again = decode(&mut snaps, &mut mem, &mut regs, &mut vfp);
    assert_eq!(
        first.base_format,
        crate::software_rasterizer::U8U8U8U8,
        "expanded to RGBA8"
    );
    assert_eq!(
        first.pixels_id, again.pixels_id,
        "an unchanged expansion keeps its identity"
    );
    assert!(Arc::ptr_eq(&first.pixels, &again.pixels), "and its buffer");

    // The PALETTE moves under a texture whose own bytes never do.
    mem.guest_store(pal as usize + 1, 99);
    let repalette = decode(&mut snaps, &mut mem, &mut regs, &mut vfp);
    assert_ne!(
        first.pixels_id, repalette.pixels_id,
        "new colours are a new buffer"
    );
    assert_ne!(
        &first.pixels[..],
        &repalette.pixels[..],
        "and they are actually different"
    );

    // And the INDICES move.
    mem.guest_store(tex as usize + 5, 3);
    let reindex = decode(&mut snaps, &mut mem, &mut regs, &mut vfp);
    assert_ne!(
        repalette.pixels_id, reindex.pixels_id,
        "new indices are a new buffer"
    );
}

/// A PALETTED TEXTURE RE-PROVES FROM BOTH ITS RANGES, OR NOT AT ALL.
///
/// The expansion is a function of two guest ranges - the indices and the
/// colour table - but the kept decode and the kept set used to record only
/// the index range's stamp, and the buffer they hold is the host-built
/// expansion, which is in neither range's snapshot entry. The stamp proof
/// therefore always declined on the pointer compare and the ladder always
/// re-decoded: correct only because the re-decode re-read the palette and
/// hashed it. The palette range is now snapshotted and stamped beside the
/// indices, so an unchanged pair re-proves from the stamps alone - no byte
/// compare, no re-arming, no re-decode - and a palette-only store kills the
/// proof and produces the new colour.
#[test]
fn a_paletted_texture_reproves_from_both_stamps() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let (tex, pal) = (12 * PAGE as u32, 13 * PAGE as u32);
    for i in 0..16usize {
        mem.guest_store(tex as usize + i, (i % 4) as u8);
    }
    for e in 0..4usize {
        for (b, v) in [(0u8, 10u8), (1, 20), (2, 30), (3, 255)] {
            mem.guest_store(pal as usize + e * 4 + b as usize, v.wrapping_add(e as u8));
        }
    }
    let words = [0u32, (3 << 29) | (3 << 12) | 3, tex, pal >> 6];
    let binding = TextureBinding {
        unit: 0,
        addr: 0x1000,
        words,
        from_precomputed: false,
    };
    let fmt = Some(crate::software_rasterizer::P8 << 24);
    let decode = |snaps: &mut TextureSnapshots,
                  mem: &mut StampedMemory,
                  regs: &mut [u32; REG_COUNT],
                  vfp: &mut [u32; VFP_ARG_COUNT]| {
        let ctx = ctx_over(regs, vfp, mem);
        snaps.begin_scene();
        decode_texture(&ctx, snaps, &binding, fmt, None, 0).expect("a P8 texture decodes")
    };

    let first = decode(&mut snaps, &mut mem, &mut regs, &mut vfp);
    assert_eq!(&first.pixels[..4], &[10, 20, 30, 255], "texel 0 is entry 0");
    let list: Arc<[crate::capture::BoundTexture]> = vec![first.clone()].into();
    snaps.set_insert(42, 9, std::slice::from_ref(&binding), list.clone());

    // Nothing stored: the kept set re-proves from the two stamps alone.
    c.protects.set(0);
    c.borrows.set(0);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        let got = snaps
            .set_validated(&ctx, 42, 9, std::slice::from_ref(&binding))
            .expect("both stamps clean re-prove the kept set");
        assert!(Arc::ptr_eq(&got, &list));
    }
    assert_eq!(c.protects.get(), 0, "no re-arming on a clean proof");
    assert_eq!(c.borrows.get(), 0, "no byte compare on a clean proof");

    // And the kept decode does, in the next scene, without re-decoding.
    c.protects.set(0);
    c.borrows.set(0);
    let again = decode(&mut snaps, &mut mem, &mut regs, &mut vfp);
    assert!(Arc::ptr_eq(&first.pixels, &again.pixels), "same expansion");
    assert_eq!(first.pixels_id, again.pixels_id);
    assert_eq!(c.protects.get(), 0, "no re-arming on a clean proof");
    assert_eq!(c.borrows.get(), 0, "no byte compare on a clean proof");

    // The lent stamp map proves the same set for a worker, palette included.
    let lent = mem.lent();
    snaps.begin_scene();
    assert!(
        snaps
            .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
            .is_some(),
        "the worker proof covers the palette range too"
    );

    // A palette-only store: the set dies, the worker declines but keeps its
    // entry, and the re-decode carries the new colour.
    mem.guest_store(pal as usize + 1, 99);
    snaps.begin_scene();
    assert!(
        snaps
            .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
            .is_none(),
        "a written palette declines the worker proof"
    );
    assert!(snaps.snapshot_sets.contains_key(&42), "entry kept");
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        assert!(
            snaps
                .set_validated(&ctx, 42, 9, std::slice::from_ref(&binding))
                .is_none(),
            "a written palette kills the kept set"
        );
    }
    let repalette = decode(&mut snaps, &mut mem, &mut regs, &mut vfp);
    assert_eq!(
        &repalette.pixels[..4],
        &[10, 99, 30, 255],
        "the new palette entry is the texel"
    );
    assert_ne!(first.pixels_id, repalette.pixels_id);

    // Written with the SAME bytes, the palette is the same table: the ladder
    // compares and the expansion - buffer and identity - survives.
    mem.guest_store(pal as usize + 1, 99);
    let same = decode(&mut snaps, &mut mem, &mut regs, &mut vfp);
    assert!(Arc::ptr_eq(&repalette.pixels, &same.pixels));
    assert_eq!(repalette.pixels_id, same.pixels_id);
}

/// Freed guest memory must not keep serving its old geometry.
#[test]
fn a_freed_range_drops_its_vertex_snapshot() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 12 * PAGE as u32;

    let first = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        snaps.get_or_read_vertices(&ctx, addr, 1024)
    };
    snaps.invalidate_range(addr, 1024);
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    let again = snaps.get_or_read_vertices(&ctx, addr, 1024);
    assert!(
        !Arc::ptr_eq(&first, &again),
        "a freed range must be re-read"
    );
}

/// An address whose new bytes are recognised through the CONTENT index (they equal a buffer
/// held under another address) must not keep its OLD snapshot: the next read with no store
/// in between has to see the new bytes, not what the address held before.
#[test]
fn a_content_hit_drops_the_addresss_stale_vertex_snapshot() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let (a, b) = (12 * PAGE, 20 * PAGE);
    for i in 0..64 {
        mem.guest_store(b + i, i as u8 + 1);
    }
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        assert!(
            snaps
                .get_or_read_vertices(&ctx, a as u32, 64)
                .iter()
                .all(|&v| v == 0)
        );
        snaps.get_or_read_vertices(&ctx, b as u32, 64);
    }
    for i in 0..64 {
        mem.guest_store(a + i, i as u8 + 1);
    }
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        assert_eq!(
            snaps.get_or_read_vertices(&ctx, a as u32, 64)[5],
            6,
            "the new bytes, via the content index"
        );
    }
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    snaps.begin_scene();
    let again = snaps.get_or_read_vertices(&ctx, a as u32, 64);
    assert_eq!(
        again[5], 6,
        "a later read with no store between must not hand back the address's OLD snapshot"
    );
}

/// A texture whose page is written EVERY scene must be re-read every scene - the mechanism
/// must not become sticky in the other direction.
#[test]
fn a_texture_written_every_scene_is_re_read_every_scene() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;

    let mut last: Option<Arc<[u8]>> = None;
    for scene in 0..6u8 {
        mem.guest_store(8 * PAGE + 3, scene + 1);
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        let got = snaps.get_or_read(&ctx, addr, 2048);
        assert_eq!(got[3], scene + 1, "scene {scene} must see its own write");
        if let Some(prev) = last {
            assert!(!Arc::ptr_eq(&prev, &got));
        }
        last = Some(got);
    }
}
/// A kept set re-proved in a later scene by clean stamps alone: no byte
/// compare and no re-arming of store trapping over its pages. The pages
/// were armed when the snapshot was established and a clean stamp says
/// nothing accessed them since, so re-arming is pure per-scene work.
/// A guest store still kills the set, and an epoch renumber still
/// falls back to the full proof and answers correctly.
#[test]
fn a_clean_stamp_reproves_a_kept_set_without_rearming() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    let len = 2 * PAGE;
    mem.bytes[addr as usize..addr as usize + len].fill(3);
    let words = [0x1111_2222, 0x3333_4444, 0, 0];
    let binding = TextureBinding {
        unit: 0,
        addr,
        words,
        from_precomputed: false,
    };
    let list: Arc<[crate::capture::BoundTexture]> = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        let pixels = snaps.get_or_read(&ctx, addr, len);
        let tex = crate::capture::BoundTexture {
            unit: 0,
            base_format: 0x0c,
            swizzle: 0,
            tex_type: 3,
            width: 64,
            height: 64,
            stride: 256,
            faces: 1,
            face_bytes: len as u32,
            levels: 1,
            declared_levels: 1,
            data_addr: addr,
            pixels,
            pixels_id: 7,
            u_addr_mode: 0,
            v_addr_mode: 0,
            lod_bias: 0,
            lod_min: 0,
            min_filter: 0,
            mag_filter: 0,
            mip_filter: 0,
            gamma: 0,
            yuv_profile: 0,
        };
        snaps.decoded.insert(
            (addr, words),
            DecodedEntry {
                res: Ok(tex.clone()),
                snap: Some((addr, len)),
                valid_scene: snaps.scene_seq,
                stamp: snaps.proof_stamp((addr, len)),
                used_frame: snaps.frame_seq,
                palette: None,
            },
        );
        let list: Arc<[crate::capture::BoundTexture]> = vec![tex].into();
        snaps.set_insert(42, 9, std::slice::from_ref(&binding), list.clone());
        list
    };
    // Later scene, nothing stored: clean stamps answer alone.
    c.protects.set(0);
    c.borrows.set(0);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        let got = snaps
            .set_validated(&ctx, 42, 9, std::slice::from_ref(&binding))
            .expect("clean stamps re-prove the kept set");
        assert!(Arc::ptr_eq(&got, &list));
    }
    assert_eq!(c.protects.get(), 0, "no re-arming on a clean proof");
    assert_eq!(c.borrows.get(), 0, "no byte compare on a clean proof");
    assert_eq!(snaps.stamps.get(&(addr, len)), Some(&snaps.scene_stamp));
    assert!(snaps.checked_this_scene.contains(&(addr, len)));
    // Past the rebase retain window: the map stamp must
    // advance with each proof, or the retain drops it and
    // every memo-proven texture pays the full ladder.
    let first_stamp = snaps.scene_stamp;
    for _ in 0..140 {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        assert!(
            snaps
                .set_validated(&ctx, 42, 9, std::slice::from_ref(&binding))
                .is_some()
        );
        assert_eq!(snaps.stamps.get(&(addr, len)), Some(&snaps.scene_stamp));
        assert!(snaps.checked_this_scene.contains(&(addr, len)));
    }
    assert!(snaps.scene_stamp > first_stamp + 128);
    assert_eq!(c.protects.get(), 0, "still no re-arming");
    assert_eq!(c.borrows.get(), 0, "still no byte compare");
    // Epoch renumber: the recorded stamp translates across
    // the rebase, so the stamp proof answers and the next
    // scene is clean-stamp cheap again.
    mem.epoch.store(254, Ordering::SeqCst);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        let got = snaps
            .set_validated(&ctx, 42, 9, std::slice::from_ref(&binding))
            .expect("stamp proof after an epoch renumber");
        assert!(Arc::ptr_eq(&got, &list));
        assert_eq!(got[0].pixels[0], 3);
    }
    c.protects.set(0);
    c.borrows.set(0);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        assert!(
            snaps
                .set_validated(&ctx, 42, 9, std::slice::from_ref(&binding))
                .is_some()
        );
    }
    assert_eq!(c.protects.get(), 0, "no re-arming after renumber");
    assert_eq!(c.borrows.get(), 0);
    // A guest store kills the set: the stamp proof declines and the
    // full proof sees different bytes.
    mem.guest_store(addr as usize + 5, 9);
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    snaps.begin_scene();
    assert!(
        snaps
            .set_validated(&ctx, 42, 9, std::slice::from_ref(&binding))
            .is_none(),
        "a stored-into texture must not re-prove"
    );
}

/// A kept set proven from a LENT stamp map alone - no guest
/// context, so no guest-memory lock for a worker to wait on -
/// and a written set DECLINED with its entry intact for the
/// guest thread's full ladder, not dropped as `set_validated`
/// would drop it.
#[test]
fn a_lent_stamp_map_proves_a_kept_set_and_declines_without_dropping_it() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    let len = 2 * PAGE;
    mem.bytes[addr as usize..addr as usize + len].fill(3);
    let words = [0x1111_2222, 0x3333_4444, 0, 0];
    let binding = TextureBinding {
        unit: 0,
        addr,
        words,
        from_precomputed: false,
    };
    let list: Arc<[crate::capture::BoundTexture]> = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        let pixels = snaps.get_or_read(&ctx, addr, len);
        let tex = crate::capture::BoundTexture {
            unit: 0,
            base_format: 0x0c,
            swizzle: 0,
            tex_type: 3,
            width: 64,
            height: 64,
            stride: 256,
            faces: 1,
            face_bytes: len as u32,
            levels: 1,
            declared_levels: 1,
            data_addr: addr,
            pixels,
            pixels_id: 7,
            u_addr_mode: 0,
            v_addr_mode: 0,
            lod_bias: 0,
            lod_min: 0,
            min_filter: 0,
            mag_filter: 0,
            mip_filter: 0,
            gamma: 0,
            yuv_profile: 0,
        };
        snaps.decoded.insert(
            (addr, words),
            DecodedEntry {
                res: Ok(tex.clone()),
                snap: Some((addr, len)),
                valid_scene: snaps.scene_seq,
                stamp: snaps.proof_stamp((addr, len)),
                used_frame: snaps.frame_seq,
                palette: None,
            },
        );
        let list: Arc<[crate::capture::BoundTexture]> = vec![tex].into();
        snaps.set_insert(42, 9, std::slice::from_ref(&binding), list.clone());
        list
    };
    let lent = mem.lent();
    // Later scene, nothing stored: the lent map alone proves it,
    // borrowing no bytes and re-arming nothing.
    c.borrows.set(0);
    c.protects.set(0);
    snaps.begin_scene();
    let live_scene = snaps.scene_seq;
    let got = snaps
        .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
        .expect("clean stamps prove the kept set from the lent map");
    assert!(Arc::ptr_eq(&got, &list));
    assert_eq!(c.borrows.get(), 0, "no guest bytes read");
    assert_eq!(c.protects.get(), 0, "no re-arming");
    // The worker proof is for a deferred scene, not the live
    // one: it must not mark the entry valid for the live scene
    // or the snapshot checked in it, or a guest draw could skip
    // its dirty check on this proof's strength.
    assert_ne!(
        snaps.snapshot_sets.get(&42).map(|e| e.valid_scene),
        Some(live_scene),
        "worker proof does not claim the live scene"
    );
    assert!(
        !snaps.checked_this_scene.contains(&(addr, len)),
        "worker proof does not mark the snapshot checked"
    );
    // A guest store: stamps decline, and the entry survives
    // whole for the guest thread's ladder to decide.
    mem.guest_store(addr as usize, 9);
    snaps.begin_scene();
    assert!(
        snaps
            .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
            .is_none(),
        "a stored-into texture must not prove from stamps"
    );
    let entry = snaps
        .snapshot_sets
        .get(&42)
        .expect("a stamp decline keeps the entry");
    assert!(entry.deps.is_some(), "deps restored on decline");
    // The full ladder then decides it - and drops it, as before.
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    assert!(
        snaps
            .set_validated(&ctx, 42, 9, std::slice::from_ref(&binding))
            .is_none(),
        "changed bytes kill the set on the full ladder"
    );
    assert!(!snaps.snapshot_sets.contains_key(&42));
}

/// A kept set over one texture at `addr` (rebased `addr - base`
/// in `mem`), established through the guest ladder and inserted
/// under `key`/`tag` - the fixture the lent-map tests prove
/// against. Returns the binding and the finished list.
fn kept_set(
    mem: &mut StampedMemory,
    snaps: &mut TextureSnapshots,
    regs: &mut [u32; REG_COUNT],
    vfp: &mut [u32; VFP_ARG_COUNT],
    base: u32,
    addr: u32,
    len: usize,
    key: u64,
    tag: u64,
) -> (TextureBinding, Arc<[crate::capture::BoundTexture]>) {
    let words = [0x1111_2222, 0x3333_4444, 0, 0];
    let binding = TextureBinding {
        unit: 0,
        addr,
        words,
        from_precomputed: false,
    };
    let ctx = ctx_over_base(regs, vfp, mem, base);
    snaps.begin_scene();
    let pixels = snaps.get_or_read(&ctx, addr, len);
    let tex = crate::capture::BoundTexture {
        unit: 0,
        base_format: 0x0c,
        swizzle: 0,
        tex_type: 3,
        width: 64,
        height: 64,
        stride: 256,
        faces: 1,
        face_bytes: len as u32,
        levels: 1,
        declared_levels: 1,
        data_addr: addr,
        pixels,
        pixels_id: 7,
        u_addr_mode: 0,
        v_addr_mode: 0,
        lod_bias: 0,
        lod_min: 0,
        min_filter: 0,
        mag_filter: 0,
        mip_filter: 0,
        gamma: 0,
        yuv_profile: 0,
    };
    snaps.decoded.insert(
        (addr, words),
        DecodedEntry {
            res: Ok(tex.clone()),
            snap: Some((addr, len)),
            valid_scene: snaps.scene_seq,
            stamp: snaps.proof_stamp((addr, len)),
            used_frame: snaps.frame_seq,
            palette: None,
        },
    );
    let list: Arc<[crate::capture::BoundTexture]> = vec![tex].into();
    snaps.set_insert(key, tag, std::slice::from_ref(&binding), list.clone());
    (binding, list)
}

/// A stamp landing overlapping the proof declines it - still in
/// flight across the scan, or completing during it - and the
/// dependency stamp does not advance over the landing. This is
/// the interleaving that read clean for ever when the proof
/// recorded the armed epoch while a writer that had loaded the
/// old epoch was still between load and store.
#[test]
fn a_stamp_landing_overlapping_the_proof_declines_it() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    let len = 2 * PAGE;
    mem.bytes[addr as usize..addr as usize + len].fill(3);
    let (binding, list) = kept_set(&mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, len, 42, 9);
    let lent = mem.lent();
    let dep_stamp = |snaps: &TextureSnapshots| {
        snaps
            .snapshot_sets
            .get(&42)
            .and_then(|e| e.deps.as_ref())
            .and_then(|deps| deps.first())
            .and_then(|dep| dep.stamp)
    };
    let recorded = dep_stamp(&snaps).expect("dep stamp recorded");
    snaps.begin_scene();
    // A stamper in flight across the scan.
    lent.activity.lock().unwrap().in_flight = 1;
    assert!(
        snaps
            .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
            .is_none(),
        "an in-flight stamp landing declines the proof"
    );
    assert_eq!(dep_stamp(&snaps), Some(recorded), "dep stamp not advanced");
    assert!(
        snaps.snapshot_sets.get(&42).is_some_and(|e| e.deps.is_some()),
        "entry kept on an activity decline"
    );
    // A stamper completing during the scan.
    lent.activity.lock().unwrap().in_flight = 0;
    lent.complete_on_scan.store(1, Ordering::SeqCst);
    assert!(
        snaps
            .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
            .is_none(),
        "a stamp landing completing during the scan declines the proof"
    );
    assert_eq!(dep_stamp(&snaps), Some(recorded), "dep stamp not advanced");
    // Quiescent again: the same proof answers.
    let got = snaps
        .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
        .expect("quiescent stamps prove the kept set");
    assert!(Arc::ptr_eq(&got, &list));
    assert_ne!(dep_stamp(&snaps), Some(recorded), "dep stamp advanced");
}

/// A collision and a per-scene (`deps: None`) entry both decline
/// from stamps with the entry kept; the full ladder then keeps
/// the collision entry too and drops the per-scene one.
#[test]
fn stamp_only_collision_and_per_scene_entries_decline_kept() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    let len = 2 * PAGE;
    mem.bytes[addr as usize..addr as usize + len].fill(3);
    let (binding, _list) =
        kept_set(&mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, len, 42, 9);
    let lent = mem.lent();
    snaps.begin_scene();
    // Same key, different bindings: a fold collision.
    let other = TextureBinding {
        words: [9, 9, 9, 9],
        ..binding
    };
    assert!(
        snaps
            .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&other))
            .is_none(),
        "a collision declines from stamps"
    );
    assert!(
        snaps.snapshot_sets.get(&42).is_some_and(|e| e.deps.is_some()),
        "collision entry kept, deps intact"
    );
    // A per-scene entry: no deps to prove from.
    snaps.snapshot_sets.get_mut(&42).unwrap().deps = None;
    assert!(
        snaps
            .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
            .is_none(),
        "a per-scene entry declines from stamps"
    );
    assert!(snaps.snapshot_sets.contains_key(&42), "per-scene entry kept");
    // The full ladder drops the per-scene entry, as before.
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    assert!(
        snaps
            .set_validated(&ctx, 42, 9, std::slice::from_ref(&binding))
            .is_none(),
        "the ladder drops a per-scene entry"
    );
    assert!(!snaps.snapshot_sets.contains_key(&42));
}

/// A set carrying a dropped unit and a degraded (level-0
/// only) unit still proves across scenes: the dropped unit's
/// verdict is a function of its binding and the recorded
/// format (a format change clears every set), and the
/// degraded unit's level-0 range proves like any other dep.
/// Before this, either unit poisoned the whole set to
/// per-scene (`deps: None`): every scene declined
/// deps-none on the prover and rebuilt the set on the
/// present head's apply ladder - 8.2 such declines a
/// present on the phone log, the largest compare-decline
/// family. The drop is re-noted on each proof, on the
/// null-handle cadence.
#[test]
fn a_set_with_dropped_and_degraded_units_proves_across_scenes() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let len = 2 * PAGE;
    let good_addr = 8 * PAGE as u32;
    let degraded_addr = 16 * PAGE as u32;
    mem.bytes[good_addr as usize..good_addr as usize + len].fill(3);
    mem.bytes[degraded_addr as usize..degraded_addr as usize + len].fill(5);
    let (good, good_list) =
        kept_set(&mut mem, &mut snaps, &mut regs, &mut vfp, 0, good_addr, len, 1, 9);
    let dropped = TextureBinding {
        unit: 1,
        addr: 12 * PAGE as u32,
        words: [0x2222_3333, 0x4444_5555, 0, 0],
        from_precomputed: false,
    };
    snaps.decoded.insert(
        (dropped.addr, dropped.words),
        DecodedEntry {
            res: Err(5),
            snap: None,
            valid_scene: snaps.scene_seq,
            stamp: None,
            used_frame: snaps.frame_seq,
            palette: None,
        },
    );
    let degraded = TextureBinding {
        unit: 2,
        addr: degraded_addr,
        words: [0x3333_4444, 0x5555_6666, 0, 0],
        from_precomputed: false,
    };
    let degraded_tex = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        let pixels = snaps.get_or_read(&ctx, degraded_addr, len);
        let mut tex = good_list[0].clone();
        tex.unit = 2;
        tex.data_addr = degraded_addr;
        tex.pixels = pixels;
        tex
    };
    snaps.decoded.insert(
        (degraded.addr, degraded.words),
        DecodedEntry {
            res: Ok(degraded_tex.clone()),
            snap: Some((degraded_addr, len)),
            valid_scene: snaps.scene_seq,
            stamp: snaps.proof_stamp((degraded_addr, len)),
            used_frame: snaps.frame_seq,
            palette: None,
        },
    );
    let bindings = [good, dropped, degraded];
    let list: Arc<[crate::capture::BoundTexture]> =
        vec![good_list[0].clone(), degraded_tex].into();
    let key = fold_set_key(9, &bindings);
    snaps.set_insert(key, 9, &bindings, list.clone());
    let lent = mem.lent();
    let drops_before = TEXTURE_DROPS[5].load(Ordering::Relaxed);
    // Clean stamps prove the whole set on the prover.
    snaps.begin_scene();
    let got = snaps
        .set_validated_stamp_only(&lent, 0, key, 9, &bindings)
        .expect("dropped and degraded units do not poison the set");
    assert!(Arc::ptr_eq(&got, &list));
    assert!(
        TEXTURE_DROPS[5].load(Ordering::Relaxed) > drops_before,
        "the dropped unit is re-noted on the proof"
    );
    // Written identically, the compare proves it instead of
    // declining deps-none to the apply ladder.
    mem.guest_store(good_addr as usize, 3);
    mem.guest_store(degraded_addr as usize, 5);
    snaps.begin_scene();
    let snaps = Arc::new(Mutex::new(snaps));
    let mut span = vec![0u8; 16 * 24];
    for binding in &bindings {
        let at = binding.unit as usize * 24;
        span[at..at + 4].copy_from_slice(&binding.addr.to_le_bytes());
        for (i, w) in binding.words.iter().enumerate() {
            span[at + 4 + i * 4..at + 8 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    let mut job = StampJob::for_test(
        1,
        vec![Some(Box::new(DeferredTextures {
            span: Some(span.into_boxed_slice()),
            fheader: 9,
            want: 0,
            albedo: None,
            vert: None,
        }))],
    );
    let stats = StampStats::default();
    prove_stamp_job(
        &snaps,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    match job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag) {
        Some(TexSet::Hit(got)) => assert!(Arc::ptr_eq(got, &list)),
        _ => panic!("the compare must prove a dropped/degraded set"),
    }
    let s = stats.snapshot();
    assert_eq!(
        (s.compare_hits, s.compare_declines, s.decline_deps_none),
        (1, 0, 0)
    );
}

/// Dropped-unit set bench, ignored, local synthetic:
/// thirty-two sets a scene, each one good 128 KiB dep plus
/// a dropped unit, proved over fifty scenes. Old arm:
/// every proof declines deps-none and the set rebuilds on
/// the apply ladder. New arm: stamp hits. Counts are
/// printed, not asserted, so the same bench runs on both
/// arms; times are this host's, not a phone's.
#[test]
#[ignore]
fn dropped_unit_set_bench() {
    const SETS: usize = 32;
    const LEN: usize = 32 * PAGE;
    const SCENES: usize = 50;
    let mut mem = StampedMemory::new(1600 * PAGE, Counters::default());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let mut sets = Vec::new();
    for i in 0..SETS {
        let addr = ((8 + i * 40) * PAGE) as u32;
        mem.bytes[addr as usize..addr as usize + LEN].fill(3);
        let (good, list) =
            kept_set(&mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, LEN, 1, 9);
        let dropped = TextureBinding {
            unit: 1,
            addr: addr + (36 * PAGE) as u32,
            words: [0x2222_3333, 0x4444_5555, 0, 0],
            from_precomputed: false,
        };
        snaps.decoded.insert(
            (dropped.addr, dropped.words),
            DecodedEntry {
                res: Err(5),
                snap: None,
                valid_scene: snaps.scene_seq,
                stamp: None,
                used_frame: snaps.frame_seq,
                palette: None,
            },
        );
        let bindings = [good, dropped];
        let key = fold_set_key(9, &bindings);
        snaps.set_insert(key, 9, &bindings, list);
        sets.push((key, bindings));
    }
    let lent = mem.lent();
    let mut hits = 0usize;
    let started = std::time::Instant::now();
    for _ in 0..SCENES {
        snaps.begin_scene();
        for (key, bindings) in &sets {
            if snaps
                .set_validated_stamp_only(&lent, 0, *key, 9, bindings)
                .is_some()
            {
                hits += 1;
            }
        }
    }
    eprintln!(
        "dropped-unit set bench (local synthetic): {SCENES} scenes of {SETS} sets in {:?}, stamp hits {hits}/{}",
        started.elapsed(),
        SETS * SCENES
    );
}

/// The lent map proves at a non-zero region base: offsets are
/// rebased by the handle's base, so a store at the rebased page
/// declines and the same set proves clean before it.
#[test]
fn a_lent_stamp_map_proves_at_a_nonzero_base() {
    let base = 0x8000_0000u32;
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = base + 8 * PAGE as u32;
    let len = 2 * PAGE;
    mem.bytes[8 * PAGE..8 * PAGE + len].fill(3);
    let (binding, list) =
        kept_set(&mut mem, &mut snaps, &mut regs, &mut vfp, base, addr, len, 42, 9);
    let lent = mem.lent();
    snaps.begin_scene();
    let got = snaps
        .set_validated_stamp_only(&lent, base, 42, 9, std::slice::from_ref(&binding))
        .expect("clean stamps prove at a non-zero base");
    assert!(Arc::ptr_eq(&got, &list));
    mem.guest_store(8 * PAGE, 9);
    snaps.begin_scene();
    assert!(
        snaps
            .set_validated_stamp_only(&lent, base, 42, 9, std::slice::from_ref(&binding))
            .is_none(),
        "a store at the rebased page declines"
    );
}

/// Wrap and rebase through the lent map: a rebase renumbers
/// the epoch and the dep's copied stamp translates across it,
/// so the same list proves with no ladder recapture; a guest
/// store after the rebase still declines; a wrap disowns the
/// stamp outright and only the ladder recovers it.
#[test]
fn wrap_and_rebase_through_the_lent_map_rebase_proves_wrap_declines() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    let len = 2 * PAGE;
    mem.bytes[addr as usize..addr as usize + len].fill(3);
    // Stamp inside the rebase retain window: armed at 201,
    // above the floor a rebase at 253 chooses (125).
    mem.epoch.store(200, Ordering::SeqCst);
    let (binding, list) = kept_set(&mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, len, 42, 9);
    let lent = mem.lent();
    // Rebase: epoch near the ceiling, the arm renumbers it
    // down and the recorded stamp translates by the shift.
    mem.epoch.store(253, Ordering::SeqCst);
    snaps.begin_scene();
    let got = snaps
        .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
        .expect("a rebase proves the lent proof by translation");
    assert!(Arc::ptr_eq(&got, &list), "the same list across a rebase");
    assert_eq!(snaps.scene_stamp, 130, "253 rebased by 124, then armed");
    // A guest store after the rebase stamps at the renumbered
    // epoch and declines, exactly as it would have before it.
    mem.guest_store(addr as usize, 3);
    snaps.begin_scene();
    assert!(
        snaps
            .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
            .is_none(),
        "a store after a rebase declines the lent proof"
    );
    assert!(snaps.snapshot_sets.contains_key(&42), "entry kept over a store");
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        let got = snaps
            .set_validated(&ctx, 42, 9, std::slice::from_ref(&binding))
            .expect("the ladder re-establishes the set after a store");
        assert!(Arc::ptr_eq(&got, &list));
    }
    snaps.begin_scene();
    assert!(
        snaps
            .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
            .is_some(),
        "the lent proof answers at the rebased epoch"
    );
    // Wrap: with renumbering refused, the arm zeroes the map
    // and restarts the epoch instead.
    lent.rebase_refused.store(true, Ordering::SeqCst);
    mem.epoch.store(254, Ordering::SeqCst);
    snaps.begin_scene();
    assert!(
        snaps
            .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
            .is_none(),
        "a wrap declines the lent proof"
    );
    assert!(snaps.snapshot_sets.contains_key(&42), "entry kept over a wrap");
    assert_eq!(mem.epoch.load(Ordering::SeqCst), 1, "epoch restarted");
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        let got = snaps
            .set_validated(&ctx, 42, 9, std::slice::from_ref(&binding))
            .expect("the ladder re-establishes the set after a wrap");
        assert!(Arc::ptr_eq(&got, &list));
    }
    snaps.begin_scene();
    assert!(
        snaps
            .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
            .is_some(),
        "the lent proof answers after the wrap"
    );
}

/// A stamp below the rebase floor has no translation: the
/// pages it named were renumbered to 0, so shifting it would
/// invent a proof. It declines and the ladder recaptures.
#[test]
fn a_below_floor_stamp_declines_across_a_rebase() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    let len = 2 * PAGE;
    mem.bytes[addr as usize..addr as usize + len].fill(3);
    // Armed at epoch 2, far below the floor (125) a rebase
    // at 253 chooses.
    let (binding, list) = kept_set(&mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, len, 42, 9);
    let lent = mem.lent();
    mem.epoch.store(253, Ordering::SeqCst);
    snaps.begin_scene();
    assert!(
        snaps
            .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
            .is_none(),
        "a below-floor stamp declines across a rebase"
    );
    assert!(snaps.snapshot_sets.contains_key(&42), "entry kept");
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    let got = snaps
        .set_validated(&ctx, 42, 9, std::slice::from_ref(&binding))
        .expect("the ladder recaptures a below-floor stamp");
    assert!(Arc::ptr_eq(&got, &list));
}

/// A stamp fresh at one rebase and unproven until the next
/// still translates through both: 253 rebased at floor 125
/// lands at 129, above the next floor (122 at epoch 250),
/// and lands at 8. The rebases are armed without proving
/// the dep between them, or the first proof would refresh
/// the stamp and the chain would never be exercised.
#[test]
fn a_fresh_stamp_survives_two_rebases_without_a_proof_between() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    let len = 2 * PAGE;
    mem.bytes[addr as usize..addr as usize + len].fill(3);
    mem.epoch.store(200, Ordering::SeqCst);
    let (binding, list) = kept_set(&mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, len, 42, 9);
    let lent = mem.lent();
    // The dep was proven at the last epoch before the first
    // rebase; the cache's own stamp map says the same.
    let generation = snaps.stamp_generation;
    snaps.stamps.insert((addr, len), 253);
    snaps
        .snapshot_sets
        .get_mut(&42)
        .and_then(|e| e.deps.as_mut())
        .and_then(|deps| deps.first_mut())
        .expect("kept dep")
        .stamp = Some((253, generation));
    mem.epoch.store(253, Ordering::SeqCst);
    snaps.begin_scene();
    snaps.arm_scene_stamp_map(&lent, 0);
    assert_eq!(snaps.scene_stamp, 130, "first rebase armed");
    mem.epoch.store(250, Ordering::SeqCst);
    snaps.begin_scene();
    snaps.arm_scene_stamp_map(&lent, 0);
    assert_eq!(snaps.scene_stamp, 130, "second rebase armed");
    snaps.begin_scene();
    let got = snaps
        .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
        .expect("a fresh stamp proves across two rebases");
    assert!(Arc::ptr_eq(&got, &list), "the same list across two rebases");
}

/// Palette and identity stamps are copies like a dep's, and
/// translate across a rebase on the same terms: the paletted
/// set proves from both ranges, and an evicted identity
/// restores from its recorded stamp without a hash.
#[test]
fn palette_and_identity_stamps_survive_a_rebase() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let (tex, pal) = (12 * PAGE as u32, 13 * PAGE as u32);
    for i in 0..16usize {
        mem.bytes[tex as usize + i] = (i % 4) as u8;
    }
    for e in 0..4usize {
        for (b, v) in [(0u8, 10u8), (1, 20), (2, 30), (3, 255)] {
            mem.bytes[pal as usize + e * 4 + b as usize] = v.wrapping_add(e as u8);
        }
    }
    let words = [0u32, (3 << 29) | (3 << 12) | 3, tex, pal >> 6];
    let binding = TextureBinding {
        unit: 0,
        addr: 0x1000,
        words,
        from_precomputed: false,
    };
    let fmt = Some(crate::software_rasterizer::P8 << 24);
    // Armed at 201, inside the retain window of a rebase
    // at 253, for both the index and palette ranges.
    mem.epoch.store(200, Ordering::SeqCst);
    let first = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        decode_texture(&ctx, &mut snaps, &binding, fmt, None, 0).expect("a P8 texture decodes")
    };
    let list: Arc<[crate::capture::BoundTexture]> = vec![first.clone()].into();
    snaps.set_insert(42, 9, std::slice::from_ref(&binding), list.clone());
    let lent = mem.lent();
    mem.epoch.store(253, Ordering::SeqCst);
    snaps.begin_scene();
    c.borrows.set(0);
    let got = snaps
        .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
        .expect("both palette stamps translate across a rebase");
    assert!(Arc::ptr_eq(&got, &list), "the same expansion across a rebase");
    assert_eq!(c.borrows.get(), 0, "no byte compare across a rebase");
    // Identity: an evicted range whose recorded stamp
    // predates the rebase restores its identity from the
    // translated stamp, unhashed.
    let addr = 20 * PAGE as u32;
    let len = PAGE;
    mem.bytes[addr as usize..addr as usize + len].fill(7);
    snaps.identity_history.insert(
        (addr, len),
        vec![IdentityHistoryEntry {
            hash: [11, 22],
            id: 999,
            stamp: Some((201, snaps.stamp_generation - 1)),
        }],
    );
    snaps.begin_scene();
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    let _ = snaps.get_or_read(&ctx, addr, len);
    assert_eq!(
        snaps.pixel_ids.get(&(addr, len)).map(|p| p.id),
        Some(999),
        "identity restored across a rebase"
    );
}

/// The synthetic the phone log prices: three hundred kept
/// sets, one forced rebase, every set proven in the scene
/// after it. Before translation every one missed on the
/// generation check and paid the guest ladder; now none do.
#[test]
fn three_hundred_sets_prove_across_a_forced_rebase() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(512 * PAGE, c);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    mem.epoch.store(200, Ordering::SeqCst);
    let mut bindings = Vec::new();
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        for i in 0..300u32 {
            let addr = (i + 2) * PAGE as u32;
            let len = PAGE;
            let pixels = snaps.get_or_read(&ctx, addr, len);
            let words = [0x1111_2222, 0x3333_4444, 0, 0];
            let tex = crate::capture::BoundTexture {
                unit: 0,
                base_format: 0x0c,
                swizzle: 0,
                tex_type: 3,
                width: 64,
                height: 64,
                stride: 256,
                faces: 1,
                face_bytes: len as u32,
                levels: 1,
                declared_levels: 1,
                data_addr: addr,
                pixels,
                pixels_id: 7,
                u_addr_mode: 0,
                v_addr_mode: 0,
                lod_bias: 0,
                lod_min: 0,
                min_filter: 0,
                mag_filter: 0,
                mip_filter: 0,
                gamma: 0,
                yuv_profile: 0,
            };
            snaps.decoded.insert(
                (addr, words),
                DecodedEntry {
                    res: Ok(tex.clone()),
                    snap: Some((addr, len)),
                    valid_scene: snaps.scene_seq,
                    stamp: snaps.proof_stamp((addr, len)),
                    used_frame: snaps.frame_seq,
                    palette: None,
                },
            );
            let binding = TextureBinding {
                unit: 0,
                addr,
                words,
                from_precomputed: false,
            };
            let list: Arc<[crate::capture::BoundTexture]> = vec![tex].into();
            snaps.set_insert(1000 + u64::from(i), 9, std::slice::from_ref(&binding), list);
            bindings.push(binding);
        }
    }
    let lent = mem.lent();
    mem.epoch.store(253, Ordering::SeqCst);
    snaps.begin_scene();
    let misses = bindings
        .iter()
        .enumerate()
        .filter(|(i, binding)| {
            snaps
                .set_validated_stamp_only(&lent, 0, 1000 + *i as u64, 9, std::slice::from_ref(binding))
                .is_none()
        })
        .count();
    assert_eq!(misses, 0, "300 sets, one rebase, no stamp misses");
}

/// Every stamp decline names its reason, so a miss count in
/// the log can be split by cause instead of guessed at.
#[test]
fn stamp_declines_name_their_reason() {
    use super::snapshots::{StampDecline, StampSetOutcome};
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    let len = 2 * PAGE;
    mem.bytes[addr as usize..addr as usize + len].fill(3);
    let (binding, _list) = kept_set(&mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, len, 42, 9);
    let lent = mem.lent();
    let decline = |snaps: &mut TextureSnapshots, key: u64, binding: &TextureBinding| {
        snaps.begin_scene();
        match snaps.set_validated_stamp_outcome(None, &lent, 0, key, 9, std::slice::from_ref(binding)) {
            StampSetOutcome::Miss(reason) => reason,
            StampSetOutcome::Hit(..) => panic!("expected a decline"),
            StampSetOutcome::Activity => panic!("expected a decline, got activity"),
        }
    };
    assert_eq!(decline(&mut snaps, 999, &binding), StampDecline::NoEntry);
    let other = TextureBinding {
        words: [9, 9, 9, 9],
        ..binding
    };
    assert_eq!(decline(&mut snaps, 42, &other), StampDecline::Collision);
    let dep_stamp = snaps
        .snapshot_sets
        .get(&42)
        .and_then(|e| e.deps.as_ref())
        .and_then(|deps| deps.first())
        .and_then(|dep| dep.stamp)
        .expect("kept dep stamp");
    let set_dep_stamp = |snaps: &mut TextureSnapshots, stamp: Option<(u8, u64)>| {
        snaps
            .snapshot_sets
            .get_mut(&42)
            .and_then(|e| e.deps.as_mut())
            .and_then(|deps| deps.first_mut())
            .expect("kept dep")
            .stamp = stamp;
    };
    set_dep_stamp(&mut snaps, None);
    assert_eq!(decline(&mut snaps, 42, &binding), StampDecline::NoStamp);
    set_dep_stamp(&mut snaps, Some((dep_stamp.0, dep_stamp.1 + 99)));
    assert_eq!(decline(&mut snaps, 42, &binding), StampDecline::Generation);
    set_dep_stamp(&mut snaps, Some(dep_stamp));
    let resident = snaps.entries.get(&(addr, len)).expect("resident").clone();
    snaps.entries.insert((addr, len), vec![9u8; len].into());
    assert_eq!(
        decline(&mut snaps, 42, &binding),
        StampDecline::ResidentDiffers
    );
    snaps.entries.insert((addr, len), resident);
    mem.guest_store(addr as usize, 3);
    assert_eq!(decline(&mut snaps, 42, &binding), StampDecline::Dirty);
    snaps.snapshot_sets.get_mut(&42).expect("kept set").deps = None;
    assert_eq!(decline(&mut snaps, 42, &binding), StampDecline::DepsNone);
    // The counters carry the same names into the prover line.
    let stats = StampStats::default();
    for reason in [
        StampDecline::NoEntry,
        StampDecline::Collision,
        StampDecline::DepsNone,
        StampDecline::NoStamp,
        StampDecline::Generation,
        StampDecline::ResidentDiffers,
        StampDecline::Dirty,
    ] {
        stats.note_decline(reason);
    }
    let s = stats.snapshot();
    assert_eq!(
        (
            s.decline_no_entry,
            s.decline_collision,
            s.decline_deps_none,
            s.decline_no_stamp,
            s.decline_generation,
            s.decline_resident_differs,
            s.decline_dirty
        ),
        (1, 1, 1, 1, 1, 1, 1)
    );
    let report = s.report();
    for name in [
        "no-entry 1",
        "collision 1",
        "deps-none 1",
        "no-stamp 1",
        "generation 1",
        "resident-differs 1",
        "dirty 1",
    ] {
        assert!(report.contains(name), "report names {name}: {report}");
    }
}

/// One deferred draw carrying `tex`, geometry empty - the
/// stamp prover touches neither.
fn deferred_draw(tex: Option<Box<DeferredTextures>>) -> DeferredGeometry {
    DeferredGeometry {
        index_addr: 0,
        index_len: 0,
        index_elem: 2,
        index_wrap: 0,
        streams: Arc::from([]),
        bound_streams: [0; crate::vita::gxmctx::MAX_VERTEX_STREAMS],
        base: Arc::from([]),
        layout: RowLayout::default(),
        stride: 0,
        single_stream: false,
        tex,
    }
}

/// A sampler-block span binding `binding` at unit 0, every other
/// unit unbound - the parse `prove_deferred_textures` runs.
fn sampler_span(binding: &TextureBinding) -> Box<[u8]> {
    let mut span = vec![0u8; 16 * 24];
    span[0..4].copy_from_slice(&binding.addr.to_le_bytes());
    for (i, w) in binding.words.iter().enumerate() {
        span[4 + i * 4..8 + i * 4].copy_from_slice(&w.to_le_bytes());
    }
    span.into_boxed_slice()
}

/// `prove_deferred_textures` across chunk boundaries: the
/// previous draw's answer carries over a snapshot-lock release,
/// a draw with no deferred textures stays positional, an
/// unprovable set is a `Miss`, and the guest thread's live
/// scene state on the shared cache is untouched throughout.
#[test]
fn prove_deferred_textures_chunks_without_touching_the_live_scene() {
    let base = 0x8000_0000u32;
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = base + 8 * PAGE as u32;
    let len = 2 * PAGE;
    mem.bytes[8 * PAGE..8 * PAGE + len].fill(3);
    // The set key the prover folds from the span and program.
    let probe = TextureBinding {
        unit: 0,
        addr,
        words: [0x1111_2222, 0x3333_4444, 0, 0],
        from_precomputed: false,
    };
    let key = fold_set_key(9, std::slice::from_ref(&probe));
    let (binding, list) =
        kept_set(&mut mem, &mut snaps, &mut regs, &mut vfp, base, addr, len, key, 9);
    let lent = mem.lent();
    // The guest thread is mid-scene on the shared cache.
    snaps.begin_scene();
    let live_scene = snaps.scene_seq;
    let entry_scene = snaps.snapshot_sets.get(&key).map(|e| e.valid_scene);
    let snaps = Arc::new(Mutex::new(snaps));
    let tex = |span: Option<Box<[u8]>>| {
        Some(Box::new(DeferredTextures {
            span,
            fheader: 9,
            want: 0,
            albedo: None,
            vert: None,
        }))
    };
    // Forty draws: past the default sixteen-draw chunk, so the
    // span-less draws cross at least one lock release. Draw 20
    // defers nothing; the last binds a set the cache cannot
    // prove.
    let mut geo = Vec::new();
    for i in 0..40 {
        geo.push(deferred_draw(match i {
            0 => tex(Some(sampler_span(&binding))),
            20 => None,
            39 => tex(Some(sampler_span(&TextureBinding {
                addr: base + 32 * PAGE as u32,
                ..binding
            }))),
            _ => tex(None),
        }));
    }
    let mut job = ResolveJob {
        frame: 1,
        failed: false,
        scenes: vec![ResolveScene {
            id: 1,
            continues: false,
            geo,
            windows: Vec::new(),
            out: Vec::new(),
            tex_out: Vec::new(),
        }],
    };
    prove_deferred_textures(
        &snaps,
        &lent.handle(base),
        None,
        &mut job,
        &StampStats::default(),
    );
    let tex_out = &job.scenes[0].tex_out;
    assert_eq!(tex_out.len(), 40, "every draw positional");
    for (i, out) in tex_out.iter().enumerate() {
        match i {
            20 => assert!(out.is_none(), "no deferred textures, no answer"),
            39 => assert!(
                matches!(out.as_ref().map(|t| &t.frag), Some(TexSet::Miss(..))),
                "an unprovable set is a Miss for the ladder"
            ),
            _ => match out.as_ref().map(|t| &t.frag) {
                Some(TexSet::Hit(got)) => {
                    assert!(Arc::ptr_eq(got, &list), "draw {i} proven from stamps")
                }
                _ => panic!("draw {i} must prove from stamps"),
            },
        }
    }
    let snaps = snaps.lock().unwrap();
    assert_eq!(snaps.scene_seq, live_scene, "no scene begun on the cache");
    assert_eq!(
        snaps.snapshot_sets.get(&key).map(|e| e.valid_scene),
        entry_scene,
        "entry validity still names the guest's scene"
    );
    assert!(
        snaps.checked_this_scene.is_empty(),
        "no snapshot marked checked in the live scene"
    );
}

/// Geometry-only compute beside a live scene: marks untouched,
/// bytes positional and exact, and a tex-carrying job declines
/// whole for the guest ladder instead of beginning a scene.
#[test]
fn geometry_compute_leaves_live_scene_marks_and_declines_tex() {
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    mem.bytes[42 * PAGE..42 * PAGE + 16].fill(9);
    let (st, _list) = state_with_kept_set(&mut mem, &binding);
    let snaps = st.texture_snapshots.clone();
    {
        let mut s = snaps.lock().unwrap();
        s.begin_scene();
        s.checked_this_scene.insert((123, 456));
    }
    let live_scene = snaps.lock().unwrap().scene_seq;
    let key = fold_set_key(9, std::slice::from_ref(&binding));
    let entry_scene = snaps
        .lock()
        .unwrap()
        .snapshot_sets
        .get(&key)
        .map(|e| e.valid_scene);
    let make_job = |tex: bool| {
        let geo = (0..40)
            .map(|i| {
                let mut g = deferred_draw(if tex && i == 3 {
                    Some(Box::new(DeferredTextures {
                        span: Some(sampler_span(&binding)),
                        fheader: 9,
                        want: 0,
                        albedo: None,
                        vert: None,
                    }))
                } else {
                    None
                });
                g.index_addr = (40 * PAGE) as u32;
                g.index_len = 6;
                g.index_elem = 2;
                g.bound_streams[0] = (41 * PAGE) as u32;
                g.stride = 4;
                g.single_stream = true;
                g
            })
            .collect();
        ResolveJob {
            frame: 1,
            failed: false,
            scenes: vec![ResolveScene {
                id: 1,
                continues: false,
                geo,
                windows: (0..40)
                    .map(|_| (vec![((42 * PAGE) as u32, vec![0u8; 16].into())], Vec::new()))
                    .collect(),
                out: Vec::new(),
                tex_out: Vec::new(),
            }],
        }
    };
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
    let mut job = make_job(false);
    assert!(compute_geometry_job_chunked(&mut job, &snaps, &ctx, 16));
    assert!(!job.failed);
    assert_eq!(job.scenes[0].out.len(), 40);
    for (indices, vertices) in &job.scenes[0].out {
        assert_eq!(&indices[..], &[0, 0, 1, 0, 2, 0]);
        assert_eq!(&vertices[..], &[7u8; 12]);
    }
    for (mw, _) in &job.scenes[0].windows {
        assert_eq!(&mw[0].1[..], &[9u8; 16]);
    }
    assert!(job.scenes[0].tex_out.is_empty());
    {
        let s = snaps.lock().unwrap();
        assert_eq!(s.scene_seq, live_scene, "no scene begun");
        assert_eq!(
            s.snapshot_sets.get(&key).map(|e| e.valid_scene),
            entry_scene,
            "entry validity still names the guest scene"
        );
        assert_eq!(
            s.checked_this_scene.iter().copied().collect::<Vec<_>>(),
            vec![(123, 456)],
            "live checked marks untouched"
        );
    }
    // Equivalence with the full compute on a tex-free job.
    let mut full = make_job(false);
    {
        let mut s = snaps.lock().unwrap();
        compute_resolve_job(&mut s, &ctx, &mut full);
    }
    for (a, b) in job.scenes[0].out.iter().zip(full.scenes[0].out.iter()) {
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
    }
    // Tex present: decline whole, untouched.
    let mut declined = make_job(true);
    assert!(!compute_geometry_job_chunked(
        &mut declined, &snaps, &ctx, 16
    ));
    assert!(declined.failed);
    assert!(declined.scenes[0].out.is_empty());
    assert!(declined.scenes[0].geo[3].tex.is_some());
}

/// A failed posted job is recomputed whole at apply, not
/// applied over empty geometry.
#[test]
fn failed_posted_job_recomputes_at_apply() {
    let _guard = attach_none();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, _list) = state_with_kept_set(&mut mem, &binding);
    end_scene_with_deferred_draw(&mut st, &binding);
    let mut job = st.take_resolve_job(u64::MAX);
    assert_eq!(job.scenes.len(), 1);
    job.failed = true;
    st.async_resolve.slot.lock().unwrap().done.push(job);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
    st.apply_posted_resolve(&ctx);
    let scene = &st.capture.scenes[0];
    assert_eq!(&scene.draws[0].indices[..], &[0, 0, 1, 0, 2, 0]);
    assert_eq!(&scene.draws[0].vertices[..], &[7u8; 12]);
    assert!(!scene.draws[0].textures.is_empty());
    assert_eq!(scene.deferred_id, 0);
}

/// A delayed stamp-miss apply beside an open live scene
/// must neither take the live scene's proven shortcut over
/// bytes written since that proof, nor leave its own proof
/// marked as the live scene's: a guest rewrite after the
/// apply, drawn later in the same live scene, must be seen.
#[test]
fn delayed_apply_beside_open_scene_leaves_no_live_marks() {
    use super::state_resolve::FinishMemo;
    let _guard = attach_none();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    end_scene_with_deferred_draw(&mut st, &binding);
    let old_id = st.capture.scenes[0].deferred_id;
    let key = fold_set_key(9, std::slice::from_ref(&binding));
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    // The next scene opens and proves the set for itself.
    {
        let mut ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.begin_scene(&mut ctx, None, None, 0, None);
    }
    assert!(st.scene_open());
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        let live = st
            .texture_snapshots
            .lock()
            .unwrap()
            .set_validated(&ctx, key, 9, std::slice::from_ref(&binding))
            .expect("the live scene proves the kept set");
        assert!(Arc::ptr_eq(&live, &list));
    }
    // The guest rewrites the texture, then the old scene's
    // stamp miss applies beside the open live scene.
    mem.guest_store(8 * PAGE, 0xAB);
    let mut job = StampJob::for_test(
        old_id,
        vec![Some(Box::new(DeferredTextures {
            span: Some(sampler_span(&binding)),
            fheader: 9,
            want: 0,
            albedo: None,
            vert: None,
        }))],
    );
    job.out = vec![Some(ResolvedTextures {
        frag: TexSet::miss(key, Arc::from([binding])),
        vert: None,
        fheader: 9,
        albedo: None,
    })];
    st.async_resolve.slot.lock().unwrap().stamp_done.push(job);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.apply_posted_resolve(&ctx);
    }
    let applied = &st.capture.scenes[0].draws[0].textures;
    assert!(
        applied[0].pixels.contains(&0xAB),
        "the delayed apply re-proves over the rewrite, not the live shortcut"
    );
    // The guest rewrites again and draws later in the same
    // live scene: its re-validation must see the new byte,
    // through the ladder rebuild a live draw would run.
    mem.guest_store(8 * PAGE, 0xCD);
    let live = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        let validated = st
            .texture_snapshots
            .lock()
            .unwrap()
            .set_validated(&ctx, key, 9, std::slice::from_ref(&binding));
        match validated {
            Some(list) => list,
            None => {
                st.finish_textures(
                    &ctx,
                    ResolvedTextures {
                        frag: TexSet::miss(key, Arc::from([binding])),
                        vert: None,
                        fheader: 9,
                        albedo: None,
                    },
                    &mut FinishMemo::default(),
                )
                .0
            }
        }
    };
    assert!(
        live[0].pixels.contains(&0xCD),
        "the live scene re-proves after the delayed apply"
    );
}

/// The inline settle's form of the same fence: a
/// tex-carrying pending scene read beside an open live
/// scene re-proves over a rewrite since the live proof,
/// and leaves no marks the live scene can shortcut on.
#[test]
fn inline_settle_beside_open_scene_leaves_no_live_marks() {
    use super::state_resolve::FinishMemo;
    let _guard = attach_none();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    end_scene_with_deferred_draw(&mut st, &binding);
    let key = fold_set_key(9, std::slice::from_ref(&binding));
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let mut ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.begin_scene(&mut ctx, None, None, 0, None);
    }
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        let live = st
            .texture_snapshots
            .lock()
            .unwrap()
            .set_validated(&ctx, key, 9, std::slice::from_ref(&binding))
            .expect("the live scene proves the kept set");
        assert!(Arc::ptr_eq(&live, &list));
    }
    mem.guest_store(8 * PAGE, 0xAB);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_deferred_geometry(&ctx);
    }
    assert!(
        st.capture.scenes[0].draws[0].textures[0]
            .pixels
            .contains(&0xAB),
        "the inline settle re-proves over the rewrite"
    );
    mem.guest_store(8 * PAGE, 0xCD);
    let live = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        let validated = st
            .texture_snapshots
            .lock()
            .unwrap()
            .set_validated(&ctx, key, 9, std::slice::from_ref(&binding));
        match validated {
            Some(list) => list,
            None => {
                st.finish_textures(
                    &ctx,
                    ResolvedTextures {
                        frag: TexSet::miss(key, Arc::from([binding])),
                        vert: None,
                        fheader: 9,
                        albedo: None,
                    },
                    &mut FinishMemo::default(),
                )
                .0
            }
        }
    };
    assert!(
        live[0].pixels.contains(&0xCD),
        "the live scene re-proves after the inline settle"
    );
}

// ---- The stamp prover worker attach ----

/// Serialises the tests that flip the process-wide attach
/// flags, and restores them on drop however the test ends.
struct AttachGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

fn attach_stamp_prover() -> AttachGuard {
    let guard = attach_none();
    set_stamp_prover_attached(true);
    guard
}

/// The same lock with every attach flag off: a test whose
/// scene must keep its descriptions cannot run beside a
/// test that attaches a worker.
fn attach_none() -> AttachGuard {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    set_resolver_attached(false);
    set_geometry_worker_attached(false);
    set_stamp_prover_attached(false);
    AttachGuard(guard)
}

impl Drop for AttachGuard {
    fn drop(&mut self) {
        set_stamp_prover_attached(false);
        set_geometry_worker_attached(false);
        set_resolver_attached(false);
    }
}

/// A capture draw with nothing in it yet: the settle fills its
/// indices, vertices and textures.
fn empty_draw() -> crate::capture::Draw {
    crate::capture::Draw {
        primitive: 0,
        index_format: 0,
        index_count: 3,
        vertices: crate::capture::no_bytes(),
        vertex_stride: 4,
        attributes: Arc::from([]),
        indices: crate::capture::no_bytes(),
        uniforms: Vec::new(),
        textures: crate::capture::no_textures(),
        vertex_textures: crate::capture::no_textures(),
        render_state: Arc::new(crate::capture::RenderState::default()),
        blend: crate::capture::BlendState::default(),
        fragment_program_header: 9,
        exposure: 1.0,
        material: crate::capture::FragmentMaterial::default(),
        world: [0.0; 16],
        vprog: crate::capture::no_bytes(),
        fprog: crate::capture::no_bytes(),
        fprog_patched_vprog: crate::capture::no_bytes(),
        vert_sa: crate::capture::no_bytes(),
        frag_sa: crate::capture::no_bytes(),
        frag_sa_addr: 0,
        mem_windows: Vec::new(),
        frag_mem_windows: Vec::new(),
        frag_store_windows: Vec::new(),
        shader_expanded: false,
    }
}

/// A state whose snapshot cache already holds the kept set for
/// `binding` (key folded as the prover folds it, program 9),
/// over `mem`. Returns the state and the kept list.
fn state_with_kept_set(
    mem: &mut StampedMemory,
    binding: &TextureBinding,
) -> (VitaState, Arc<[crate::capture::BoundTexture]>) {
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let key = fold_set_key(9, std::slice::from_ref(binding));
    let (_, list) = kept_set(
        mem,
        &mut snaps,
        &mut regs,
        &mut vfp,
        0,
        binding.addr,
        2 * PAGE,
        key,
        9,
    );
    let mut st = VitaState::new(0, (64 * PAGE) as u32, Box::new(DeterministicWorld::default()));
    st.texture_snapshots = Arc::new(Mutex::new(snaps));
    (st, list)
}

/// One ended scene in `st`: a draw whose geometry description
/// reads real index/vertex bytes from `mem` and whose textures
/// are deferred under `binding`.
fn end_scene_with_deferred_draw(st: &mut VitaState, binding: &TextureBinding) {
    let mut geo = deferred_draw(Some(Box::new(DeferredTextures {
        span: Some(sampler_span(binding)),
        fheader: 9,
        want: 0,
        albedo: None,
        vert: None,
    })));
    geo.index_addr = (40 * PAGE) as u32;
    geo.index_len = 6;
    geo.index_elem = 2;
    geo.bound_streams[0] = (41 * PAGE) as u32;
    geo.stride = 4;
    geo.single_stream = true;
    st.scene = Some(crate::capture::Scene {
        draws: vec![empty_draw()],
        ..Default::default()
    });
    st.deferred_geometry = vec![geo];
    st.end_scene();
}

fn stamp_binding() -> TextureBinding {
    TextureBinding {
        unit: 0,
        addr: (8 * PAGE) as u32,
        words: [0x1111_2222, 0x3333_4444, 0, 0],
        from_precomputed: false,
    }
}

fn stamped_mem_with_geometry() -> StampedMemory {
    let mut mem = StampedMemory::new(64 * PAGE, Counters::default());
    mem.bytes[8 * PAGE..10 * PAGE].fill(3);
    mem.bytes[40 * PAGE..40 * PAGE + 6].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
    mem.bytes[41 * PAGE..41 * PAGE + 12].fill(7);
    mem
}

/// An activity decline is retried on the worker, bounded: a
/// landing completing during the first two scans still proves
/// on the third attempt, and the counters say so. A landing
/// that never quiesces declines after the bound, as a miss.
#[test]
fn stamp_worker_retries_activity_declines_bounded() {
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    lent.complete_on_scan.store(2, Ordering::SeqCst);
    let mut job = StampJob::for_test(
        1,
        vec![Some(Box::new(DeferredTextures {
            span: Some(sampler_span(&binding)),
            fheader: 9,
            want: 0,
            albedo: None,
            vert: None,
        }))],
    );
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        None,
        &mut job,
        &stats,
    );
    match job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag) {
        Some(TexSet::Hit(got)) => assert!(Arc::ptr_eq(got, &list)),
        _ => panic!("the third attempt must prove from stamps"),
    }
    let s = stats.snapshot();
    assert_eq!(
        (s.hits, s.misses, s.activity_declines, s.retries),
        (1, 0, 2, 2)
    );

    // Never quiescent: four attempts, then a miss for the ladder.
    lent.complete_on_scan.store(100, Ordering::SeqCst);
    let mut job = StampJob::for_test(
        2,
        vec![Some(Box::new(DeferredTextures {
            span: Some(sampler_span(&binding)),
            fheader: 9,
            want: 0,
            albedo: None,
            vert: None,
        }))],
    );
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        None,
        &mut job,
        &stats,
    );
    assert!(matches!(
        job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
        Some(TexSet::Miss(..))
    ));
    let s = stats.snapshot();
    assert_eq!((s.hits, s.misses), (1, 1));
    assert_eq!(s.activity_declines, 2 + 4, "bounded at four attempts");
    assert_eq!(s.retries, 2 + 3);
}

/// The split flag: a stamp prover defers textures without
/// taking the guest thread's scene marks over. `begin_scene`
/// on the guest thread still begins a scene on the shared
/// cache - the worker never does - and the full resolver flag
/// stays off, so nothing queues geometry to a worker that
/// would wait on guest memory.
#[test]
fn stamp_attach_keeps_guest_begin_scene_and_resolver_off() {
    let _guard = attach_stamp_prover();
    assert!(stamp_prover_attached());
    assert!(!resolver_attached(), "stamp attach is not resolver attach");
    let mut mem = stamped_mem_with_geometry();
    let (mut st, _) = state_with_kept_set(&mut mem, &stamp_binding());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let before = st.texture_snapshots.lock().unwrap().scene_seq;
    {
        let mut ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.begin_scene(&mut ctx, None, None, 0, None);
    }
    assert_eq!(
        st.texture_snapshots.lock().unwrap().scene_seq,
        before + 1,
        "the guest thread still begins the cache scene"
    );
}

/// EndScene queues the scene's texture proving to the worker;
/// the guest settle waits for it, applies the proven list, and
/// reads the geometry itself - indices and vertices land
/// non-empty, from the guest thread's geometry-only settle.
#[test]
fn end_scene_queues_stamp_job_and_settle_reads_geometry() {
    let _guard = attach_stamp_prover();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    let handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let worker = std::thread::spawn(move || run_stamp_prover(handles, lent.handle(0), None));
    end_scene_with_deferred_draw(&mut st, &binding);
    assert_eq!(
        st.async_resolve.stamp_stats().queued,
        1,
        "queued at EndScene"
    );
    assert!(
        st.pending_geometry[0].1[0].tex.is_none(),
        "texture descriptions moved to the stamp job"
    );
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_deferred_geometry(&ctx);
    }
    let scene = &st.capture.scenes[0];
    assert_eq!(scene.deferred_id, 0);
    assert!(Arc::ptr_eq(&scene.draws[0].textures, &list), "stamp-proven list applied");
    assert_eq!(&*scene.draws[0].indices, &[0, 0, 1, 0, 2, 0]);
    assert_eq!(scene.draws[0].vertices.len(), 12);
    assert!(scene.draws[0].vertices.iter().all(|&b| b == 7));
    let s = st.async_resolve.stamp_stats();
    assert_eq!((s.hits, s.misses, s.failed), (1, 0, 0));
    st.async_resolve.stop();
    worker.join().expect("stamp worker stops");
}

/// The geometry worker arm: a flip over a tex-free scene
/// queues its geometry instead of reading it on the guest
/// thread, the worker posts it, and the settle applies
/// geometry and stamp-proven textures whole. A scene
/// still carrying descriptions settles inline instead.
#[test]
fn flip_queues_tex_free_geometry_to_the_worker() {
    let _guard = attach_stamp_prover();
    set_geometry_worker_attached(true);
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    let stamp_handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let stamp_worker =
        std::thread::spawn(move || run_stamp_prover(stamp_handles, lent.handle(0), None));
    let geo_handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let mut worker_bytes = vec![0u8; 64 * PAGE];
    worker_bytes[40 * PAGE..40 * PAGE + 6].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
    worker_bytes[41 * PAGE..41 * PAGE + 12].fill(7);
    let geo_worker = std::thread::spawn(move || {
        let mut worker_mem = SliceMemory(&mut worker_bytes);
        run_geometry_worker(geo_handles, &mut worker_mem, 0)
    });
    end_scene_with_deferred_draw(&mut st, &binding);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_at_flip(&ctx);
    }
    assert!(st.pending_geometry.is_empty(), "flip took the geometry into a job");
    assert_eq!(st.async_resolve.settle_stats().geometry_queued, 1);
    st.async_resolve.wait_idle();
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.apply_posted_resolve(&ctx);
    }
    let scene = &st.capture.scenes[0];
    assert_eq!(scene.deferred_id, 0);
    assert!(Arc::ptr_eq(&scene.draws[0].textures, &list));
    assert_eq!(&*scene.draws[0].indices, &[0, 0, 1, 0, 2, 0]);
    assert_eq!(scene.draws[0].vertices.len(), 12);
    st.async_resolve.stop();
    stamp_worker.join().expect("stamp worker stops");
    geo_worker.join().expect("geometry worker stops");

    // Tex-carrying: no stamp prover took the descriptions,
    // so the flip settles inline and queues nothing.
    set_stamp_prover_attached(false);
    let mut mem = stamped_mem_with_geometry();
    let (mut st, _list) = state_with_kept_set(&mut mem, &binding);
    end_scene_with_deferred_draw(&mut st, &binding);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_at_flip(&ctx);
    }
    assert_eq!(st.async_resolve.settle_stats().geometry_queued, 0);
    assert_eq!(&*st.capture.scenes[0].draws[0].indices, &[0, 0, 1, 0, 2, 0]);
    assert!(!st.capture.scenes[0].draws[0].textures.is_empty());
}

/// A geometry job the worker already posted, with no
/// presenter head between flips to apply it, used to count
/// as backpressure at the next flip: the guest settled
/// inline whole - applying the posted job and reading the
/// new frame's geometry serially - although the worker was
/// idle. Applying the posted job at the flip is the cheap
/// half the decline already paid; the new geometry then
/// queues to the idle worker instead of reading serially.
#[test]
fn flip_applies_posted_geometry_and_queues_the_next_frame() {
    let _guard = attach_stamp_prover();
    set_geometry_worker_attached(true);
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    let stamp_handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let stamp_worker =
        std::thread::spawn(move || run_stamp_prover(stamp_handles, lent.handle(0), None));
    let geo_handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let mut worker_bytes = vec![0u8; 64 * PAGE];
    worker_bytes[40 * PAGE..40 * PAGE + 6].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
    worker_bytes[41 * PAGE..41 * PAGE + 12].fill(7);
    let geo_worker = std::thread::spawn(move || {
        let mut worker_mem = SliceMemory(&mut worker_bytes);
        run_geometry_worker(geo_handles, &mut worker_mem, 0)
    });
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    end_scene_with_deferred_draw(&mut st, &binding);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_at_flip(&ctx);
    }
    // The worker posts; no presenter applies it before the
    // guest ends and flips the next frame.
    st.async_resolve.wait_idle();
    end_scene_with_deferred_draw(&mut st, &binding);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_at_flip(&ctx);
    }
    let settle = st.async_resolve.settle_stats();
    assert_eq!(settle.geometry_queued, 2, "both flips queued their geometry");
    assert_eq!(settle.geometry_backpressure, 0);
    assert!(st.pending_geometry.is_empty());
    assert_eq!(&*st.capture.scenes[0].draws[0].indices, &[0, 0, 1, 0, 2, 0]);
    assert!(Arc::ptr_eq(&st.capture.scenes[0].draws[0].textures, &list));
    st.async_resolve.wait_idle();
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.apply_posted_resolve(&ctx);
    }
    assert_eq!(&*st.capture.scenes[1].draws[0].indices, &[0, 0, 1, 0, 2, 0]);
    assert!(Arc::ptr_eq(&st.capture.scenes[1].draws[0].textures, &list));
    st.async_resolve.stop();
    stamp_worker.join().expect("stamp worker stops");
    geo_worker.join().expect("geometry worker stops");
}

/// Posted-geometry bench, ignored, local synthetic: two
/// flips of sixteen scenes of ten deferred draws with no
/// presenter apply between them. The second flip's guest
/// time is the serial cost; run on either side of the
/// posted-apply for old-vs-new.
#[test]
#[ignore]
fn flip_posted_geometry_bench() {
    let _guard = attach_stamp_prover();
    set_geometry_worker_attached(true);
    let binding = stamp_binding();
    let (mut guest_total, mut queued, mut backpressure) =
        (std::time::Duration::ZERO, 0u64, 0u64);
    for _ in 0..20 {
        let mut mem = stamped_mem_with_geometry();
        let (mut st, _list) = state_with_kept_set(&mut mem, &binding);
        let lent = mem.lent();
        let stamp_handles = ResolverHandles {
            post: st.async_resolve.clone(),
            snaps: st.texture_snapshots.clone(),
        };
        let stamp_worker =
            std::thread::spawn(move || run_stamp_prover(stamp_handles, lent.handle(0), None));
        let geo_handles = ResolverHandles {
            post: st.async_resolve.clone(),
            snaps: st.texture_snapshots.clone(),
        };
        let mut worker_bytes = vec![0u8; 64 * PAGE];
        worker_bytes[40 * PAGE..40 * PAGE + 6].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
        worker_bytes[41 * PAGE..41 * PAGE + 12].fill(7);
        let geo_worker = std::thread::spawn(move || {
            let mut worker_mem = SliceMemory(&mut worker_bytes);
            run_geometry_worker(geo_handles, &mut worker_mem, 0)
        });
        let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
        let end_frame = |st: &mut VitaState| {
            for _ in 0..16 {
                let mut draws = Vec::new();
                let mut geos = Vec::new();
                for _ in 0..10 {
                    draws.push(empty_draw());
                    let mut geo = deferred_draw(Some(Box::new(DeferredTextures {
                        span: Some(sampler_span(&binding)),
                        fheader: 9,
                        want: 0,
                        albedo: None,
                        vert: None,
                    })));
                    geo.index_addr = (40 * PAGE) as u32;
                    geo.index_len = 6;
                    geo.index_elem = 2;
                    geo.bound_streams[0] = (41 * PAGE) as u32;
                    geo.stride = 4;
                    geo.single_stream = true;
                    geos.push(geo);
                }
                st.scene = Some(crate::capture::Scene {
                    draws,
                    ..Default::default()
                });
                st.deferred_geometry = geos;
                st.end_scene();
            }
        };
        end_frame(&mut st);
        {
            let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
            st.resolve_at_flip(&ctx);
        }
        st.async_resolve.wait_idle();
        end_frame(&mut st);
        let started = std::time::Instant::now();
        {
            let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
            st.resolve_at_flip(&ctx);
        }
        guest_total += started.elapsed();
        let settle = st.async_resolve.settle_stats();
        queued += settle.geometry_queued;
        backpressure += settle.geometry_backpressure;
        st.async_resolve.wait_idle();
        {
            let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
            st.apply_posted_resolve(&ctx);
        }
        st.async_resolve.stop();
        stamp_worker.join().expect("stamp worker stops");
        geo_worker.join().expect("geometry worker stops");
    }
    eprintln!(
        "flip posted geometry bench: 20 second flips of 16x10 draws, guest flip {guest_total:?}, geometry-queued {queued}, geometry-backpressure {backpressure}"
    );
}

/// Stamp backpressure at EndScene leaves a scene's
/// descriptions in its pending geometry, and the flip then
/// settled the whole frame inline - geometry read and guest
/// ladder on the guest thread - even with both workers up.
/// At the flip the frame is complete and its settle is
/// imminent, so the descriptions queue to the prover past
/// the EndScene cap (bounded by the pending frame) and the
/// geometry queues behind them. A prover already a frame
/// past the cap still declines: the guest settles inline
/// and helps, throttling itself instead of growing the
/// queue without bound.
#[test]
fn flip_queues_past_stamp_backpressure_instead_of_settling_inline() {
    let _guard = attach_stamp_prover();
    set_geometry_worker_attached(true);
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    let stamp_handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let stamp_worker =
        std::thread::spawn(move || run_stamp_prover(stamp_handles, lent.handle(0), None));
    let geo_handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let mut worker_bytes = vec![0u8; 64 * PAGE];
    worker_bytes[40 * PAGE..40 * PAGE + 6].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
    worker_bytes[41 * PAGE..41 * PAGE + 12].fill(7);
    let geo_worker = std::thread::spawn(move || {
        let mut worker_mem = SliceMemory(&mut worker_bytes);
        run_geometry_worker(geo_handles, &mut worker_mem, 0)
    });
    // The prover is at its EndScene cap: the scene declines
    // there and keeps its descriptions.
    st.async_resolve.slot.lock().unwrap().stamp_in_flight = stamp_queue_cap();
    end_scene_with_deferred_draw(&mut st, &binding);
    assert_eq!(st.async_resolve.stamp_stats().backpressure, 1);
    assert!(st.pending_geometry[0].1[0].tex.is_some());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_at_flip(&ctx);
    }
    assert_eq!(
        st.async_resolve.settle_stats().geometry_queued,
        1,
        "the flip queued past backpressure instead of settling inline"
    );
    assert!(st.pending_geometry.is_empty());
    assert_eq!(st.async_resolve.settle_stats().stamp_forced, 1);
    st.async_resolve.wait_geometry_applied();
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.apply_posted_resolve(&ctx);
    }
    let scene = &st.capture.scenes[0];
    assert_eq!(scene.deferred_id, 0);
    assert!(Arc::ptr_eq(&scene.draws[0].textures, &list));
    assert_eq!(&*scene.draws[0].indices, &[0, 0, 1, 0, 2, 0]);
    assert_eq!(scene.draws[0].vertices.len(), 12);
    st.async_resolve.stop();
    stamp_worker.join().expect("stamp worker stops");
    geo_worker.join().expect("geometry worker stops");

    // A prover already past the cap by more than the pending
    // frame: no forced queue, the flip settles inline whole.
    let mut mem = stamped_mem_with_geometry();
    let (mut st, _list) = state_with_kept_set(&mut mem, &binding);
    st.async_resolve.slot.lock().unwrap().stamp_in_flight = stamp_queue_cap() + 8;
    end_scene_with_deferred_draw(&mut st, &binding);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_at_flip(&ctx);
    }
    assert_eq!(st.async_resolve.settle_stats().geometry_queued, 0);
    assert_eq!(st.async_resolve.stamp_stats().queued, 0);
    assert_eq!(st.async_resolve.settle_stats().stamp_forced, 0);
    assert_eq!(&*st.capture.scenes[0].draws[0].indices, &[0, 0, 1, 0, 2, 0]);
    assert!(!st.capture.scenes[0].draws[0].textures.is_empty());

    // The default arm, no geometry worker: the flip still
    // queues past the cap, so the prover proves beside the
    // guest's geometry read instead of the guest ladder
    // deciding the scene after it.
    set_geometry_worker_attached(false);
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    let stamp_handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let stamp_worker =
        std::thread::spawn(move || run_stamp_prover(stamp_handles, lent.handle(0), None));
    st.async_resolve.slot.lock().unwrap().stamp_in_flight = stamp_queue_cap();
    end_scene_with_deferred_draw(&mut st, &binding);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_at_flip(&ctx);
    }
    assert_eq!(st.async_resolve.settle_stats().stamp_forced, 1);
    assert_eq!(st.async_resolve.settle_stats().miss_builds, 0);
    assert!(Arc::ptr_eq(&st.capture.scenes[0].draws[0].textures, &list));
    assert_eq!(&*st.capture.scenes[0].draws[0].indices, &[0, 0, 1, 0, 2, 0]);
    st.async_resolve.stop();
    stamp_worker.join().expect("stamp worker stops");
}

/// The present head applies what has posted instead of
/// idling for the rest: a stamp miss already posted is
/// finished through the ladder while the geometry job is
/// still in flight, so the apply overlaps the geometry
/// read instead of queuing behind it. And work still
/// queued when the head arrives - no worker has picked
/// it - is proved and read by the head itself, in
/// parallel with the workers, instead of waited on.
#[test]
fn present_settle_applies_posted_stamp_while_geometry_in_flight() {
    let _guard = attach_stamp_prover();
    set_geometry_worker_attached(true);
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, _list) = state_with_kept_set(&mut mem, &binding);
    end_scene_with_deferred_draw(&mut st, &binding);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_at_flip(&ctx);
    }
    // The stamp job posts tex-failed (its apply runs the
    // ladder); the geometry job is computed but held in
    // flight until the poster sees that ladder run.
    let geometry_job = {
        let mut slot = st.async_resolve.slot.lock().unwrap();
        let mut stamp_job = slot.stamp_queue.pop_front().expect("stamp job queued");
        stamp_job.failed = true;
        stamp_job.out.clear();
        slot.stamp_done.push(stamp_job);
        slot.stamp_in_flight -= 1;
        let mut job = slot
            .geometry_queue
            .pop_front()
            .expect("the flip queued its geometry");
        slot.geometry_proving
            .extend(job.scenes.iter().map(|rs| rs.id));
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        assert!(compute_geometry_job_chunked(
            &mut job,
            &st.texture_snapshots,
            &ctx,
            16
        ));
        job
    };
    let post = st.async_resolve.clone();
    let poster = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut saw_miss = false;
        while std::time::Instant::now() < deadline {
            if post.stamp_stats().applied >= 1 {
                saw_miss = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut slot = post.slot.lock().unwrap();
        slot.geometry_proving.clear();
        slot.done.push(geometry_job);
        slot.in_flight -= 1;
        post.cv.notify_all();
        saw_miss
    });
    {
        let mut ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.settle_posted_geometry(&mut ctx);
    }
    assert!(
        poster.join().expect("poster joins"),
        "the posted stamp job applied before the geometry posted"
    );
    let scene = &st.capture.scenes[0];
    assert_eq!(scene.deferred_id, 0);
    assert!(!scene.draws[0].textures.is_empty());
    assert_eq!(&*scene.draws[0].indices, &[0, 0, 1, 0, 2, 0]);

    // Queued work no worker picked: the head steals and
    // finishes it rather than waiting for a worker that
    // is busy elsewhere.
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    end_scene_with_deferred_draw(&mut st, &binding);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_at_flip(&ctx);
    }
    {
        let mut ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.settle_posted_geometry(&mut ctx);
    }
    assert!(
        st.async_resolve.settle_stats().present_helped >= 2,
        "the head proved the queued stamp job and read the queued geometry"
    );
    let scene = &st.capture.scenes[0];
    assert_eq!(scene.deferred_id, 0);
    assert!(Arc::ptr_eq(&scene.draws[0].textures, &list));
    assert_eq!(&*scene.draws[0].indices, &[0, 0, 1, 0, 2, 0]);
    assert_eq!(scene.draws[0].vertices.len(), 12);
}

/// Flip bench, ignored, local synthetic: forty-eight
/// scenes of ten deferred draws end past the thirty-two
/// stamp cap, then the guest flips with both workers up.
/// Guest flip time is the serial cost; present wait plus
/// apply is what the overlap leaves the presenter. Run
/// with `--ignored --nocapture` on either side of the
/// flip-time queue for old-vs-new guest times.
#[test]
#[ignore]
fn flip_past_stamp_cap_bench() {
    let _guard = attach_stamp_prover();
    set_geometry_worker_attached(true);
    let binding = stamp_binding();
    let (mut guest_total, mut present_total) =
        (std::time::Duration::ZERO, std::time::Duration::ZERO);
    let (mut queued, mut declines) = (0u64, 0u64);
    for _ in 0..20 {
        let mut mem = stamped_mem_with_geometry();
        let (mut st, _list) = state_with_kept_set(&mut mem, &binding);
        let lent = mem.lent();
        let stamp_handles = ResolverHandles {
            post: st.async_resolve.clone(),
            snaps: st.texture_snapshots.clone(),
        };
        let stamp_worker =
            std::thread::spawn(move || run_stamp_prover(stamp_handles, lent.handle(0), None));
        let geo_handles = ResolverHandles {
            post: st.async_resolve.clone(),
            snaps: st.texture_snapshots.clone(),
        };
        let mut worker_bytes = vec![0u8; 64 * PAGE];
        worker_bytes[40 * PAGE..40 * PAGE + 6].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
        worker_bytes[41 * PAGE..41 * PAGE + 12].fill(7);
        let geo_worker = std::thread::spawn(move || {
            let mut worker_mem = SliceMemory(&mut worker_bytes);
            run_geometry_worker(geo_handles, &mut worker_mem, 0)
        });
        for _ in 0..48 {
            let mut draws = Vec::new();
            let mut geos = Vec::new();
            for _ in 0..10 {
                draws.push(empty_draw());
                let mut geo = deferred_draw(Some(Box::new(DeferredTextures {
                    span: Some(sampler_span(&binding)),
                    fheader: 9,
                    want: 0,
                    albedo: None,
                    vert: None,
                })));
                geo.index_addr = (40 * PAGE) as u32;
                geo.index_len = 6;
                geo.index_elem = 2;
                geo.bound_streams[0] = (41 * PAGE) as u32;
                geo.stride = 4;
                geo.single_stream = true;
                geos.push(geo);
            }
            st.scene = Some(crate::capture::Scene {
                draws,
                ..Default::default()
            });
            st.deferred_geometry = geos;
            st.end_scene();
        }
        let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
        let started = std::time::Instant::now();
        {
            let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
            st.resolve_at_flip(&ctx);
        }
        guest_total += started.elapsed();
        let started = std::time::Instant::now();
        {
            let mut ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
            st.settle_posted_geometry(&mut ctx);
        }
        present_total += started.elapsed();
        let settle = st.async_resolve.settle_stats();
        queued += settle.geometry_queued;
        declines += settle.geometry_declines;
        st.async_resolve.stop();
        stamp_worker.join().expect("stamp worker stops");
        geo_worker.join().expect("geometry worker stops");
    }
    eprintln!(
        "flip past stamp cap bench: 20 flips of 48x10 draws, guest flip {guest_total:?}, present settle {present_total:?}, geometry-queued {queued}, geometry-declines {declines}"
    );
}

/// A geometry job posted to `done` while its stamp job is
/// still proving: a sync point must wait for the proof and
/// apply both, not return on `in_flight == 0` and let the
/// title rewrite buffers the apply ladder then reads for the
/// old scene. The posted-but-unapplied stamp form settles
/// the same way.
#[test]
fn geometry_sync_point_settles_posted_geometry_and_proving_stamp() {
    let _guard = attach_stamp_prover();
    set_geometry_worker_attached(true);
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);

    // Queue one flip's geometry, post it computed, and hold
    // its stamp job proving until a poster lands it.
    end_scene_with_deferred_draw(&mut st, &binding);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_at_flip(&ctx);
    }
    let mut stamp_job = {
        let mut slot = st.async_resolve.slot.lock().unwrap();
        let mut job = slot
            .geometry_queue
            .pop_front()
            .expect("the flip queued its geometry");
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        assert!(compute_geometry_job_chunked(
            &mut job,
            &st.texture_snapshots,
            &ctx,
            16
        ));
        slot.done.push(job);
        slot.in_flight -= 1;
        let stamp_job = slot.stamp_queue.pop_front().expect("stamp job queued");
        slot.stamp_proving.push(stamp_job.id);
        stamp_job
    };
    stamp_job.out = vec![Some(ResolvedTextures {
        frag: TexSet::Hit(list.clone()),
        vert: None,
        fheader: 9,
        albedo: None,
    })];
    let post = st.async_resolve.clone();
    let poster = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(100));
        let mut slot = post.slot.lock().unwrap();
        slot.stamp_proving.retain(|id| *id != stamp_job.id);
        slot.stamp_done.push(stamp_job);
        slot.stamp_in_flight -= 1;
        post.cv.notify_all();
    });
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.geometry_sync_point(&ctx);
    }
    poster.join().expect("stamp poster lands");
    let scene = &st.capture.scenes[0];
    assert_eq!(scene.deferred_id, 0, "the sync point applied both jobs");
    assert!(Arc::ptr_eq(&scene.draws[0].textures, &list));
    assert_eq!(&*scene.draws[0].indices, &[0, 0, 1, 0, 2, 0]);
    assert_eq!(scene.draws[0].vertices.len(), 12);
    let settle = st.async_resolve.settle_stats();
    assert_eq!(settle.geometry_sync_waits, 1, "one sync settle counted");
    assert!(
        settle.geometry_sync_wait_us >= 50_000,
        "the sync wait covers the proving stamp job: {}us",
        settle.geometry_sync_wait_us
    );

    // The stamp job already posted, geometry posted, nothing
    // in flight: the sync point still applies before return.
    end_scene_with_deferred_draw(&mut st, &binding);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_at_flip(&ctx);
    }
    {
        let mut slot = st.async_resolve.slot.lock().unwrap();
        let mut job = slot
            .geometry_queue
            .pop_front()
            .expect("the flip queued its geometry");
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        assert!(compute_geometry_job_chunked(
            &mut job,
            &st.texture_snapshots,
            &ctx,
            16
        ));
        slot.done.push(job);
        slot.in_flight -= 1;
        let mut stamp_job = slot.stamp_queue.pop_front().expect("stamp job queued");
        stamp_job.out = vec![Some(ResolvedTextures {
            frag: TexSet::Hit(list.clone()),
            vert: None,
            fheader: 9,
            albedo: None,
        })];
        slot.stamp_done.push(stamp_job);
        slot.stamp_in_flight -= 1;
    }
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.geometry_sync_point(&ctx);
    }
    let scene = &st.capture.scenes[1];
    assert_eq!(scene.deferred_id, 0, "posted jobs applied at the sync point");
    assert!(Arc::ptr_eq(&scene.draws[0].textures, &list));
    assert_eq!(&*scene.draws[0].indices, &[0, 0, 1, 0, 2, 0]);
    let settle = st.async_resolve.settle_stats();
    assert_eq!(settle.geometry_sync_waits, 2, "both sync settles counted");
    let report = settle.report(&st.async_resolve.stamp_stats());
    assert!(report.contains("geometry-sync-waits 2"), "{report}");
    assert!(report.contains("geometry-sync-wait"), "{report}");
}

/// Backpressure at the cap: a whole frame's scenes queue for
/// the prover, the scene past the cap keeps its textures with
/// its geometry for the guest settle's full ladder - counted,
/// never queued unboundedly, and the settle still lands
/// every scene.
#[test]
fn stamp_queue_backpressure_leaves_scene_past_cap_to_the_guest() {
    let _guard = attach_stamp_prover();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    // No worker running yet: the queue fills at the cap.
    for _ in 0..33 {
        end_scene_with_deferred_draw(&mut st, &binding);
    }
    let s = st.async_resolve.stamp_stats();
    assert_eq!((s.queued, s.backpressure), (32, 1));
    assert!(st.pending_geometry[0].1[0].tex.is_none());
    assert!(st.pending_geometry[31].1[0].tex.is_none());
    assert!(
        st.pending_geometry[32].1[0].tex.is_some(),
        "the declined scene keeps its descriptions"
    );
    let lent = mem.lent();
    let handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let worker = std::thread::spawn(move || run_stamp_prover(handles, lent.handle(0), None));
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_deferred_geometry(&ctx);
    }
    assert_eq!(st.capture.scenes.len(), 33);
    for scene in &st.capture.scenes {
        assert!(Arc::ptr_eq(&scene.draws[0].textures, &list));
        assert_eq!(scene.draws[0].vertices.len(), 12);
    }
    st.async_resolve.stop();
    worker.join().expect("stamp worker stops");
}

/// The overlap settle, counted: geometry is read before the
/// guest waits for the prover, in chunks past one chunk of
/// draws, and the settle counters name the split - one
/// settle, every draw, the one stamp job outstanding at its
/// start - while every draw lands its geometry and its
/// stamp-proven textures and the scene's deferred id clears.
#[test]
fn overlap_settle_chunks_geometry_and_counts_the_split() {
    let _guard = attach_stamp_prover();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    let handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let worker = std::thread::spawn(move || run_stamp_prover(handles, lent.handle(0), None));
    // One scene of forty draws: past two resolve chunks.
    let mut draws = Vec::new();
    let mut geos = Vec::new();
    for _ in 0..40 {
        draws.push(empty_draw());
        let mut geo = deferred_draw(Some(Box::new(DeferredTextures {
            span: Some(sampler_span(&binding)),
            fheader: 9,
            want: 0,
            albedo: None,
            vert: None,
        })));
        geo.index_addr = (40 * PAGE) as u32;
        geo.index_len = 6;
        geo.index_elem = 2;
        geo.bound_streams[0] = (41 * PAGE) as u32;
        geo.stride = 4;
        geo.single_stream = true;
        geos.push(geo);
    }
    st.scene = Some(crate::capture::Scene {
        draws,
        ..Default::default()
    });
    st.deferred_geometry = geos;
    st.end_scene();
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_deferred_geometry(&ctx);
    }
    let scene = &st.capture.scenes[0];
    assert_eq!(scene.deferred_id, 0, "geometry and stamp both applied");
    for draw in &scene.draws {
        assert!(Arc::ptr_eq(&draw.textures, &list));
        assert_eq!(&*draw.indices, &[0, 0, 1, 0, 2, 0]);
        assert_eq!(draw.vertices.len(), 12);
    }
    let settle = st.async_resolve.settle_stats();
    assert_eq!(
        (settle.settles, settle.draws, settle.stamp_outstanding),
        (1, 40, 1)
    );
    let report = settle.report(&st.async_resolve.stamp_stats());
    assert!(report.contains("flip settle: 1 settles 40 draws/settle"), "{report}");
    assert!(report.contains("stamp hits 1 misses 0 backpressure 0"), "{report}");
    st.async_resolve.stop();
    worker.join().expect("stamp worker stops");
}

/// The settle helps instead of idling: with the prover flag
/// attached but no worker running, queued stamp jobs are
/// proven by the guest thread itself rather than waited on
/// for ever, and every scene lands its proven list.
#[test]
fn settle_proves_queued_stamp_jobs_itself() {
    let _guard = attach_stamp_prover();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    for _ in 0..3 {
        end_scene_with_deferred_draw(&mut st, &binding);
    }
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_deferred_geometry(&ctx);
    }
    for scene in &st.capture.scenes {
        assert_eq!(scene.deferred_id, 0);
        assert!(Arc::ptr_eq(&scene.draws[0].textures, &list));
        assert_eq!(scene.draws[0].vertices.len(), 12);
    }
    let s = st.async_resolve.stamp_stats();
    assert_eq!((s.hits, s.misses, s.failed), (3, 0, 0));
    assert_eq!(st.async_resolve.settle_stats().helped, 3);
}

/// A flip-boundary settle owes only the scenes up to its
/// boundary: a later scene's queued stamp job is neither
/// waited on nor proven by it, and lands at its own settle.
#[test]
fn boundary_settle_leaves_later_stamp_jobs_queued() {
    let _guard = attach_stamp_prover();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    end_scene_with_deferred_draw(&mut st, &binding);
    end_scene_with_deferred_draw(&mut st, &binding);
    let first = st.capture.scenes[0].deferred_id;
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_deferred_geometry_upto(&ctx, first);
    }
    assert!(Arc::ptr_eq(&st.capture.scenes[0].draws[0].textures, &list));
    assert_eq!(st.capture.scenes[0].deferred_id, 0);
    assert_ne!(
        st.capture.scenes[1].deferred_id, 0,
        "later scene still owed"
    );
    assert_eq!(st.async_resolve.settle_stats().helped, 1);
    assert_eq!(st.async_resolve.settle_stats().stamp_left, 1);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_deferred_geometry(&ctx);
    }
    assert!(Arc::ptr_eq(&st.capture.scenes[1].draws[0].textures, &list));
    assert_eq!(st.capture.scenes[1].deferred_id, 0);
}

/// A scene ending after the prover stopped keeps its texture
/// descriptions for the guest ladder: queueing into the dead
/// queue would strand the job with nobody to prove or post it.
#[test]
fn scene_ending_after_stamp_stop_keeps_its_descriptions() {
    let _guard = attach_stamp_prover();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    end_scene_with_deferred_draw(&mut st, &binding);
    st.async_resolve.stop();
    end_scene_with_deferred_draw(&mut st, &binding);
    assert_eq!(st.async_resolve.stamp_stats().queued, 1);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_deferred_geometry(&ctx);
    }
    for scene in &st.capture.scenes {
        assert_eq!(scene.deferred_id, 0);
        assert!(Arc::ptr_eq(&scene.draws[0].textures, &list));
    }
}

/// Settle bench, ignored: sixteen scenes of forty deferred
/// draws queue to a running prover, then the guest settles.
/// Run with `--ignored --nocapture` for old-vs-new timings.
#[test]
#[ignore]
fn settle_help_bench() {
    let _guard = attach_stamp_prover();
    let binding = stamp_binding();
    let mut total = std::time::Duration::ZERO;
    for _ in 0..20 {
        let mut mem = stamped_mem_with_geometry();
        let (mut st, _list) = state_with_kept_set(&mut mem, &binding);
        let lent = mem.lent();
        let handles = ResolverHandles {
            post: st.async_resolve.clone(),
            snaps: st.texture_snapshots.clone(),
        };
        let worker = std::thread::spawn(move || run_stamp_prover(handles, lent.handle(0), None));
        for _ in 0..16 {
            let mut draws = Vec::new();
            let mut geos = Vec::new();
            for _ in 0..40 {
                draws.push(empty_draw());
                let mut geo = deferred_draw(Some(Box::new(DeferredTextures {
                    span: Some(sampler_span(&binding)),
                    fheader: 9,
                    want: 0,
                    albedo: None,
                    vert: None,
                })));
                geo.index_addr = (40 * PAGE) as u32;
                geo.index_len = 6;
                geo.index_elem = 2;
                geo.bound_streams[0] = (41 * PAGE) as u32;
                geo.stride = 4;
                geo.single_stream = true;
                geos.push(geo);
            }
            st.scene = Some(crate::capture::Scene {
                draws,
                ..Default::default()
            });
            st.deferred_geometry = geos;
            st.end_scene();
        }
        let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
        let started = std::time::Instant::now();
        {
            let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
            st.resolve_deferred_geometry(&ctx);
        }
        total += started.elapsed();
        st.async_resolve.stop();
        worker.join().expect("stamp worker stops");
    }
    eprintln!("settle bench: 20 settles of 16x40 draws in {total:?}");
}

/// One scene of `draws` deferred draws binding `binding`,
/// ended on a fresh state with no kept set: every stamp
/// proof misses and the settle's guest ladder decides.
fn miss_scene_state(binding: &TextureBinding, scenes: usize, draws: usize) -> VitaState {
    let mut st = VitaState::new(
        0,
        (64 * PAGE) as u32,
        Box::new(DeterministicWorld::default()),
    );
    for _ in 0..scenes {
        let mut scene_draws = Vec::new();
        let mut geos = Vec::new();
        for _ in 0..draws {
            scene_draws.push(empty_draw());
            let mut geo = deferred_draw(Some(Box::new(DeferredTextures {
                span: Some(sampler_span(binding)),
                fheader: 9,
                want: 0,
                albedo: None,
                vert: None,
            })));
            geo.index_addr = (40 * PAGE) as u32;
            geo.index_len = 6;
            geo.index_elem = 2;
            geo.bound_streams[0] = (41 * PAGE) as u32;
            geo.stride = 4;
            geo.single_stream = true;
            geos.push(geo);
        }
        st.scene = Some(crate::capture::Scene {
            draws: scene_draws,
            ..Default::default()
        });
        st.deferred_geometry = geos;
        st.end_scene();
    }
    st
}

/// Repeated stamp misses of one set in one settle enter the
/// guest ladder once: the other draws reuse that build, and
/// the settle counters name builds against dedup hits.
#[test]
fn settle_dedups_repeated_miss_builds() {
    let _guard = attach_stamp_prover();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let mut st = miss_scene_state(&binding, 1, 40);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_deferred_geometry(&ctx);
    }
    let first = st.capture.scenes[0].draws[0].textures.clone();
    for draw in &st.capture.scenes[0].draws {
        assert!(Arc::ptr_eq(&draw.textures, &first));
        assert_eq!(draw.vertices.len(), 12);
    }
    let settle = st.async_resolve.settle_stats();
    assert_eq!((settle.miss_builds, settle.miss_dedup), (1, 39));
    // No kept set existed, so the one ladder entry rebuilt.
    assert_eq!((settle.miss_proved, settle.miss_rebuilt), (0, 1));
    let report = settle.report(&st.async_resolve.stamp_stats());
    assert!(report.contains("miss-builds 1.0/settle"), "{report}");
    assert!(report.contains("proved 0.0/settle"), "{report}");
    assert!(report.contains("rebuilt 1.0/settle"), "{report}");
    assert!(report.contains("dedup 39.0/settle"), "{report}");
}

/// A peer core storing into a texture between two repeat
/// misses of ONE apply batch: the finish memo must not serve
/// the pre-store list while parallel resumes are live. The
/// repeat drops to the guest ladder, whose stamp proof sees
/// the store and rebuilds over the new bytes. On the baton
/// the same repeat dedups - see
/// `settle_dedups_repeated_miss_builds`.
#[test]
fn a_peer_store_between_repeat_misses_is_seen_while_parallel_resumes_are_live() {
    use super::state_resolve::FinishMemo;
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let mut st = miss_scene_state(&binding, 0, 0);
    st.texture_snapshots
        .lock()
        .unwrap()
        .set_parallel_resumes_live(true);
    let key = fold_set_key(9, std::slice::from_ref(&binding));
    let miss = || ResolvedTextures {
        frag: TexSet::miss(key, Arc::from([binding])),
        vert: None,
        fheader: 9,
        albedo: None,
    };
    let mut memo = FinishMemo::default();
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let (first, _) = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.finish_textures(&ctx, miss(), &mut memo)
    };
    assert_eq!(first.len(), 1);
    assert!(!first[0].pixels.contains(&0xAB));
    // The peer's store, inside the same apply batch, after the
    // first miss built and memoised its list.
    mem.guest_store(8 * PAGE, 0xAB);
    let (second, _) = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.finish_textures(&ctx, miss(), &mut memo)
    };
    assert!(
        !Arc::ptr_eq(&first, &second),
        "a repeat miss under parallel resumes re-enters the ladder"
    );
    assert!(
        second[0].pixels.contains(&0xAB),
        "the repeat miss serves the peer's stored byte"
    );
    let settle = st.async_resolve.settle_stats();
    assert_eq!((settle.miss_builds, settle.miss_dedup), (2, 0));
    st.texture_snapshots
        .lock()
        .unwrap()
        .set_parallel_resumes_live(false);
}

/// A stamp miss the guest ladder proves without rebuilding:
/// the guest rewrote the texture with the SAME bytes, so the
/// stamp proof declines dirty and the ladder's compare is
/// what decides. The settle counters name that outcome
/// apart from a rebuild, because the two have different
/// fixes - the compare is the cost of the first, the decode
/// of the second.
#[test]
fn settle_counts_a_ladder_proved_miss_apart_from_a_rebuild() {
    let _guard = attach_stamp_prover();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    // Same byte, stamped page: written, but unchanged.
    mem.guest_store(8 * PAGE, 3);
    // A new live scene, so no valid-scene shortcut answers
    // the ladder before its compare runs.
    st.texture_snapshots.lock().unwrap().begin_scene();
    end_scene_with_deferred_draw(&mut st, &binding);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_deferred_geometry(&ctx);
    }
    assert!(
        Arc::ptr_eq(&st.capture.scenes[0].draws[0].textures, &list),
        "the ladder proved the kept list, not a rebuild"
    );
    let s = st.async_resolve.stamp_stats();
    assert_eq!((s.hits, s.misses, s.decline_dirty), (0, 1, 1));
    let settle = st.async_resolve.settle_stats();
    assert_eq!((settle.miss_proved, settle.miss_rebuilt), (1, 0));
    let report = s.report();
    assert!(report.contains("tex-reads"), "{report}");
    assert!(report.contains("dirty-runs-unchanged"), "{report}");
    assert!(report.contains("stamp-record-declined"), "{report}");
}

/// One deferred draw's textures for `binding`, with or
/// without its own sampler span.
fn deferred_tex(binding: &TextureBinding, span: bool) -> Option<Box<DeferredTextures>> {
    Some(Box::new(DeferredTextures {
        span: span.then(|| sampler_span(binding)),
        fheader: 9,
        want: 0,
        albedo: None,
        vert: None,
    }))
}

/// A stamp miss written with identical bytes proves by
/// compare on the prover: the kept list answers, only the
/// dirty run is compared, and the hit records the armed
/// scene stamp on the resident snapshot and the set's dep -
/// so the next scene stamp-proves instead of comparing the
/// same dirty page again - while no scene mark or checked
/// range moves: those belong to the guest thread's live
/// scene, and this proof is for a deferred one.
#[test]
fn compare_proves_dirty_identical_and_records_the_stamp() {
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    mem.guest_store(8 * PAGE, 3);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let key = fold_set_key(9, std::slice::from_ref(&binding));
    let marks = |st: &VitaState| {
        let s = st.texture_snapshots.lock().unwrap();
        (
            s.scene_seq,
            s.snapshot_sets.get(&key).map(|e| e.valid_scene),
            s.checked_this_scene.clone(),
            s.checked_this_frame.clone(),
            s.decoded
                .get(&(binding.addr, binding.words))
                .map(|e| e.valid_scene),
        )
    };
    let dep_stamp = |st: &VitaState| {
        st.texture_snapshots
            .lock()
            .unwrap()
            .snapshot_sets
            .get(&key)
            .and_then(|e| e.deps.as_ref())
            .and_then(|deps| deps.first())
            .and_then(|dep| dep.stamp)
    };
    let before = marks(&st);
    let stamp_before = dep_stamp(&st).expect("dep stamp recorded at establishment");
    let protects_before = mem.c.protect_ranges.borrow().len();
    let mut job = StampJob::for_test(1, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    match job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag) {
        Some(TexSet::Hit(got)) => assert!(Arc::ptr_eq(got, &list), "kept list answers"),
        _ => panic!("dirty-identical bytes must compare-prove"),
    }
    let s = stats.snapshot();
    assert_eq!((s.hits, s.misses, s.decline_dirty), (0, 1, 1));
    assert_eq!(
        (s.compare_hits, s.compare_declines, s.compare_no_lent),
        (1, 0, 0)
    );
    assert_eq!(
        s.compare_bytes, PAGE as u64,
        "only the dirty page compares, not the whole texture"
    );
    assert_eq!(marks(&st), before, "compare writes no scene marks");
    // The dirty run was armed before it was compared - the
    // clean page under the recorded stamp is still armed
    // and is not re-armed - and the armed scene stamp is
    // now recorded on both the resident snapshot and the
    // dep the next proof reads.
    assert_eq!(
        &mem.c.protect_ranges.borrow()[protects_before..],
        &[(8 * PAGE, PAGE)],
        "compare arms only the dirty run before comparing it"
    );
    let (recorded, resident) = {
        let snaps = st.texture_snapshots.lock().unwrap();
        assert_ne!(snaps.scene_stamp, 0, "the stamp pass armed the epoch");
        (
            (snaps.scene_stamp, snaps.stamp_generation),
            snaps.stamps.get(&(binding.addr, 2 * PAGE)).copied(),
        )
    };
    assert_ne!(recorded, stamp_before, "the dep stamp advanced");
    assert_eq!(dep_stamp(&st), Some(recorded));
    assert_eq!(
        resident,
        Some(recorded.0),
        "the resident snapshot carries the recorded stamp"
    );
    let report = s.report();
    assert!(report.contains("compare-hits 1"), "{report}");
    assert!(report.contains("compare-bytes 4096"), "{report}");

    // The next scene stamp-proves the same set: no compare
    // bytes at all, where the marks-free compare paid the
    // dirty page every scene for ever.
    st.texture_snapshots.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(2, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    match job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag) {
        Some(TexSet::Hit(got)) => assert!(Arc::ptr_eq(got, &list), "kept list answers"),
        _ => panic!("the recorded stamp must prove the next scene"),
    }
    let s = stats.snapshot();
    assert_eq!((s.hits, s.misses), (1, 0), "a stamp hit, not a miss");
    assert_eq!(
        (s.compare_hits, s.compare_bytes),
        (0, 0),
        "zero compare bytes on the next scene"
    );
}

/// A compare hit reads the landing accounting twice a
/// range - quiescent before its bytes, unchanged after -
/// and the verdict the range dedup remembers is the
/// verdict the whole plan records on. Reading it a third
/// time to re-decide the plan paid a bucket scan a range
/// a present for an answer already in hand.
#[test]
fn a_compare_hit_reads_the_landing_accounting_twice_a_range() {
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (st, _list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    mem.guest_store(8 * PAGE, 3);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let reads_before = mem.c.activity_reads.get();
    let mut job = StampJob::for_test(1, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    assert!(matches!(
        job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
        Some(TexSet::Hit(_))
    ));
    assert_eq!(stats.snapshot().compare_recorded, 1);
    assert_eq!(
        mem.c.activity_reads.get() - reads_before,
        2,
        "before and after the compare, not a third read to record"
    );
}

/// Lent memory whose first borrow is the guest recording
/// its next scene beside the compare: a new scene begins
/// and arms a newer epoch while the compare is in flight,
/// as a guest thread a scene ahead of the prover does. The
/// bytes and dirty run are the kept set's own.
struct AdvancingCompareMemory {
    bytes: Vec<u8>,
    epoch: Arc<AtomicU8>,
    snaps: Arc<Mutex<TextureSnapshots>>,
    lent: LentStampMap,
    advanced: Cell<bool>,
    protects: RefCell<Vec<(usize, usize)>>,
}

impl GuestMemory for AdvancingCompareMemory {
    fn len(&self) -> usize {
        self.bytes.len()
    }
    fn note_stack_range(&self, _off: usize, _len: usize) {}
    fn read(&self, off: usize, buf: &mut [u8]) {
        buf.copy_from_slice(&self.bytes[off..off + buf.len()]);
    }
    fn write(&mut self, off: usize, bytes: &[u8]) {
        self.bytes[off..off + bytes.len()].copy_from_slice(bytes);
    }
    fn borrow(&self, off: usize, len: usize) -> Option<&[u8]> {
        if !self.advanced.replace(true) {
            let mut snaps = self.snaps.lock().unwrap();
            snaps.begin_scene();
            snaps.arm_scene_stamp_map(&self.lent, 0);
        }
        self.bytes.get(off..off.checked_add(len)?)
    }
    fn dirty_runs_since(
        &self,
        _off: usize,
        _len: usize,
        _stamp: u8,
        out: &mut Vec<(usize, usize)>,
    ) -> Option<()> {
        out.push((0, PAGE));
        Some(())
    }
    fn protect_range(&self, off: usize, len: usize) {
        self.protects.borrow_mut().push((off, len));
    }
    fn dirty_epoch(&self) -> Option<u8> {
        Some(self.epoch.load(Ordering::SeqCst))
    }
}

/// The guest a scene ahead of the prover must not cost the
/// recording: the compare's plan stamp is still exact when
/// a newer scene armed meanwhile - the ranges were armed
/// before the compare, the landing accounting stayed
/// quiescent, and a later store stamps at or after the
/// plan stamp - so the hit records it and the next scene
/// stamp-proves. Skipping the recording whenever the armed
/// stamp moved re-compared the same dirty runs every frame
/// for as long as the prover trailed the guest. Only the
/// dirty run is re-armed: the clean page under the recorded
/// stamp was never accessed and is still armed. A changed
/// store after the recording still misses: no stale hit.
#[test]
fn a_compare_hit_records_its_stamp_when_the_guest_advanced_a_scene() {
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    mem.guest_store(8 * PAGE, 3);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let mut advancing = AdvancingCompareMemory {
        bytes: mem.bytes.clone(),
        epoch: mem.epoch.clone(),
        snaps: st.texture_snapshots.clone(),
        lent: lent.clone(),
        advanced: Cell::new(false),
        protects: RefCell::new(Vec::new()),
    };
    let mut job = StampJob::for_test(1, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut advancing, 0)),
        &mut job,
        &stats,
    );
    assert!(matches!(
        job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
        Some(TexSet::Hit(got)) if Arc::ptr_eq(got, &list)
    ));
    assert_eq!(
        advancing.protects.borrow().as_slice(),
        &[(8 * PAGE, PAGE)],
        "only the dirty run re-arms, not the clean page"
    );
    let s = stats.snapshot();
    assert_eq!((s.compare_hits, s.compare_recorded), (1, 1));
    // The next scene stamp-proves at zero compare bytes.
    st.texture_snapshots.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(2, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    assert!(matches!(
        job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
        Some(TexSet::Hit(got)) if Arc::ptr_eq(got, &list)
    ));
    let s = stats.snapshot();
    assert_eq!(
        (s.hits, s.compare_hits, s.compare_bytes),
        (1, 0, 0),
        "recorded stamp proves, no re-compare"
    );
    // A changed store after the recording is not masked.
    mem.guest_store(9 * PAGE, 0xAB);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(3, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    assert!(
        matches!(
            job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
            Some(TexSet::Miss(..))
        ),
        "stale mutation after recording misses"
    );
    assert_eq!(stats.snapshot().compare_changed, 1);
}

/// A set with no stamp anywhere - dep, decode and resident
/// all cleared, no epoch armed - still records on its first
/// compare: the plan arms the epoch itself, as the stamp
/// proof arms it, instead of capturing a zero stamp the
/// verify could never record and paying the whole compare
/// every scene until some other path armed one.
#[test]
fn a_first_compare_with_no_stamp_arms_and_records() {
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    mem.guest_store(8 * PAGE, 3);
    let key = fold_set_key(9, std::slice::from_ref(&binding));
    {
        let mut snaps = st.texture_snapshots.lock().unwrap();
        snaps.begin_scene();
        snaps.stamps.remove(&(binding.addr, 2 * PAGE));
        if let Some(deps) = snaps
            .snapshot_sets
            .get_mut(&key)
            .and_then(|e| e.deps.as_mut())
        {
            deps[0].stamp = None;
        }
        if let Some(e) = snaps.decoded.get_mut(&(binding.addr, binding.words)) {
            e.stamp = None;
        }
        assert_eq!(snaps.scene_stamp, 0, "no epoch armed");
    }
    let mut job = StampJob::for_test(1, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    assert!(matches!(
        job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
        Some(TexSet::Hit(got)) if Arc::ptr_eq(got, &list)
    ));
    let s = stats.snapshot();
    assert_eq!((s.compare_hits, s.compare_recorded), (1, 1));
    assert_eq!(
        s.compare_bytes,
        (2 * PAGE) as u64,
        "no recorded stamp names runs, so the first compare is whole"
    );
    st.texture_snapshots.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(2, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    assert!(matches!(
        job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
        Some(TexSet::Hit(got)) if Arc::ptr_eq(got, &list)
    ));
    let s = stats.snapshot();
    assert_eq!(
        (s.hits, s.compare_hits, s.compare_bytes),
        (1, 0, 0),
        "the first compare's recording proves the next scene"
    );
}

/// A write after a compare hit that recorded its stamp is
/// not masked by the recording: the range was armed before
/// the compare, so the write stamps at or after the recorded
/// stamp, the next job declines dirty and by compare, and
/// the guest ladder rebuilds over the new byte.
#[test]
fn a_write_after_a_recorded_compare_hit_misses_and_rebuilds() {
    use super::state_resolve::FinishMemo;
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    mem.guest_store(8 * PAGE, 3);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(1, vec![deferred_tex(&binding, true)]);
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &StampStats::default(),
    );
    assert!(matches!(
        job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
        Some(TexSet::Hit(got)) if Arc::ptr_eq(got, &list)
    ));
    mem.guest_store(8 * PAGE, 0xAB);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(2, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    assert!(
        matches!(
            job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
            Some(TexSet::Miss(..))
        ),
        "the post-compare write misses"
    );
    let s = stats.snapshot();
    assert_eq!((s.hits, s.compare_hits, s.compare_declines), (0, 0, 1));
    let key = fold_set_key(9, std::slice::from_ref(&binding));
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let (live, _) = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.finish_textures(
            &ctx,
            ResolvedTextures {
                frag: TexSet::miss(key, Arc::from([binding])),
                vert: None,
                fheader: 9,
                albedo: None,
            },
            &mut FinishMemo::default(),
        )
    };
    assert!(!Arc::ptr_eq(&live, &list), "the ladder rebuilds");
    assert!(live[0].pixels.contains(&0xAB), "over the new byte");
}

/// Changed bytes decline the compare whole, entry and decode
/// kept for the guest ladder to decide - the compare removes
/// nothing, because a rebuild needs the host's formats.
#[test]
fn compare_declines_changed_bytes_and_keeps_the_entry() {
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (st, _list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    mem.guest_store(8 * PAGE, 9);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(1, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    assert!(matches!(
        job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
        Some(TexSet::Miss(..))
    ));
    let s = stats.snapshot();
    assert_eq!((s.compare_hits, s.compare_declines), (0, 1));
    let key = fold_set_key(9, std::slice::from_ref(&binding));
    let snaps = st.texture_snapshots.lock().unwrap();
    assert!(
        snaps
            .snapshot_sets
            .get(&key)
            .is_some_and(|e| e.deps.is_some()),
        "entry kept whole on a compare decline"
    );
    assert!(
        snaps.decoded.contains_key(&(binding.addr, binding.words)),
        "decode kept on a compare decline"
    );
}

/// The compare's changed verdict rides the miss into
/// `finish_miss`: the guest ladder is skipped and the build
/// re-reads the changed range without comparing it a second
/// time on the guest thread, where the ladder-plus-build
/// path compared the same dirty page the prover had
/// already decided.
#[test]
fn compare_changed_verdict_skips_the_guest_compare() {
    use super::state_resolve::FinishMemo;
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    mem.guest_store(8 * PAGE, 9);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(1, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    let s = stats.snapshot();
    assert_eq!((s.compare_declines, s.compare_changed), (1, 1));
    let resolved = job
        .out
        .into_iter()
        .next()
        .flatten()
        .expect("one resolved draw");
    match &resolved.frag {
        TexSet::Miss(_, _, changed) => {
            assert_eq!(changed.len(), 1, "one changed range rides the miss");
            assert_eq!(changed[0].range, (binding.addr, 2 * PAGE));
            assert!(changed[0].carry.is_some(), "with its carried copy");
        }
        TexSet::Hit(_) => panic!("changed bytes must miss"),
    }
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let (live, _) = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.finish_textures(&ctx, resolved, &mut FinishMemo::default())
    };
    assert!(!Arc::ptr_eq(&live, &list), "the set rebuilds");
    assert!(live[0].pixels.contains(&9), "over the new byte");
    let settle = st.async_resolve.settle_stats();
    assert_eq!(
        (settle.miss_changed, settle.miss_rebuilt, settle.miss_proved),
        (1, 1, 0)
    );
}

/// A noted changed range re-reads with one borrow - the
/// copy - where the same range unnoted borrows twice: once
/// to compare whole, once to copy the change it found.
#[test]
fn a_noted_changed_range_rereads_without_the_whole_compare() {
    let c = Counters::default();
    let len = 3 * PAGE;
    let mut mem = StampedMemory::new(16 * PAGE, c.clone());
    for (i, b) in mem.bytes.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    for addr in [0u32, (4 * PAGE) as u32] {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        std::hint::black_box(snaps.get_or_read(&ctx, addr, len));
    }
    snaps.begin_scene();
    snaps.end_scene_for_test();
    // No recorded stamp: the dirty-run path cannot answer,
    // so an unnoted re-read pays the whole compare.
    snaps.stamps.clear();
    mem.guest_store(7, 0xAB);
    mem.guest_store(4 * PAGE + 7, 0xCD);
    snaps.note_compare_changed(&[ChangedRange::bare((0, len))]);
    let borrows = c.borrows.get();
    let noted = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read(&ctx, 0, len)
    };
    assert_eq!(noted[7], 0xAB);
    assert_eq!(c.borrows.get() - borrows, 1, "copy only, no compare");
    assert!(snaps.compare_changed.is_empty(), "the note is consumed");
    let borrows = c.borrows.get();
    let unnoted = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read(&ctx, (4 * PAGE) as u32, len)
    };
    assert_eq!(unnoted[7], 0xCD);
    assert_eq!(c.borrows.get() - borrows, 2, "compare, then copy");
}

/// A guest write after the worker's compare proof is seen by
/// the live scene's next draw: the proof claimed no scene
/// mark, so the draw re-proves over the new bytes and
/// rebuilds instead of taking the kept list.
#[test]
fn a_write_after_compare_proof_is_seen_by_the_live_scene() {
    use super::state_resolve::FinishMemo;
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    mem.guest_store(8 * PAGE, 3);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(1, vec![deferred_tex(&binding, true)]);
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &StampStats::default(),
    );
    assert!(matches!(
        job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
        Some(TexSet::Hit(got)) if Arc::ptr_eq(got, &list)
    ));
    mem.guest_store(8 * PAGE, 0xAB);
    let key = fold_set_key(9, std::slice::from_ref(&binding));
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let (live, _) = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.finish_textures(
            &ctx,
            ResolvedTextures {
                frag: TexSet::miss(key, Arc::from([binding])),
                vert: None,
                fheader: 9,
                albedo: None,
            },
            &mut FinishMemo::default(),
        )
    };
    assert!(
        !Arc::ptr_eq(&live, &list),
        "live draw does not take the kept list"
    );
    assert!(
        live[0].pixels.contains(&0xAB),
        "live draw sees the post-proof write"
    );
}

/// Repeat sets in one job compare once: span-less draws take
/// the converted previous answer, span repeats take the
/// stamp dedup's remembered miss and then the compare
/// dedup's bindings-verified outcome.
#[test]
fn compare_dedups_repeat_sets_within_a_job() {
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    mem.guest_store(8 * PAGE, 3);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let mut tex = vec![
        deferred_tex(&binding, true),
        deferred_tex(&binding, false),
        deferred_tex(&binding, false),
    ];
    tex.extend((0..37).map(|_| deferred_tex(&binding, true)));
    let mut job = StampJob::for_test(1, tex);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    for out in &job.out {
        match out.as_ref().map(|t| &t.frag) {
            Some(TexSet::Hit(got)) => assert!(Arc::ptr_eq(got, &list)),
            _ => panic!("every repeat answers the kept list"),
        }
    }
    let s = stats.snapshot();
    assert_eq!((s.misses, s.decline_dirty, s.stamp_dedup), (1, 1, 37));
    assert_eq!((s.compare_hits, s.compare_dedup), (1, 37));
    assert_eq!(s.compare_bytes, PAGE as u64, "one compare for forty draws");
}

/// Kept sets sharing unit 0's range, each with its own unit 1:
/// the alternating-material shape whose sets differ but whose
/// largest dependency is one texture. Returns each set's
/// bindings and kept list. The shared range is `shared_len`
/// at 8 pages, each own range one page from 64 pages up.
fn kept_sets_sharing_a_range(
    mem: &mut StampedMemory,
    snaps: &mut TextureSnapshots,
    regs: &mut [u32; REG_COUNT],
    vfp: &mut [u32; VFP_ARG_COUNT],
    sets: usize,
    shared_len: usize,
) -> Vec<(Vec<TextureBinding>, Arc<[crate::capture::BoundTexture]>)> {
    let words = [0x1111_2222, 0x3333_4444, 0, 0];
    let shared = (8 * PAGE) as u32;
    mem.bytes[shared as usize..shared as usize + shared_len].fill(3);
    let mut out = Vec::new();
    for i in 0..sets {
        let own = ((64 + i * 2) * PAGE) as u32;
        mem.bytes[own as usize..own as usize + PAGE].fill(4);
        let bindings = vec![
            TextureBinding {
                unit: 0,
                addr: shared,
                words,
                from_precomputed: false,
            },
            TextureBinding {
                unit: 1,
                addr: own,
                words,
                from_precomputed: false,
            },
        ];
        let ctx = ctx_over(regs, vfp, mem);
        snaps.begin_scene();
        let mut list = Vec::new();
        for (unit, addr, len) in [(0, shared, shared_len), (1, own, PAGE)] {
            let pixels = snaps.get_or_read(&ctx, addr, len);
            let tex = crate::capture::BoundTexture {
                unit,
                base_format: 0x0c,
                swizzle: 0,
                tex_type: 3,
                width: 64,
                height: 64,
                stride: 256,
                faces: 1,
                face_bytes: len as u32,
                levels: 1,
                declared_levels: 1,
                data_addr: addr,
                pixels,
                pixels_id: 7,
                u_addr_mode: 0,
                v_addr_mode: 0,
                lod_bias: 0,
                lod_min: 0,
                min_filter: 0,
                mag_filter: 0,
                mip_filter: 0,
                gamma: 0,
                yuv_profile: 0,
            };
            snaps.decoded.insert(
                (addr, words),
                DecodedEntry {
                    res: Ok(tex.clone()),
                    snap: Some((addr, len)),
                    valid_scene: snaps.scene_seq,
                    stamp: snaps.proof_stamp((addr, len)),
                    used_frame: snaps.frame_seq,
                    palette: None,
                },
            );
            list.push(tex);
        }
        let list: Arc<[crate::capture::BoundTexture]> = list.into();
        let key = fold_set_key(9, &bindings);
        snaps.set_insert(key, 9, &bindings, list.clone());
        out.push((bindings, list));
    }
    out
}

/// Kept sets each holding a clean dependency first and a
/// second dependency beside it, every range distinct: the
/// shape a compare pays for when one dependency of a set is
/// written identically and the other is not written at all.
fn kept_sets_clean_then_own(
    mem: &mut StampedMemory,
    snaps: &mut TextureSnapshots,
    regs: &mut [u32; REG_COUNT],
    vfp: &mut [u32; VFP_ARG_COUNT],
    sets: usize,
    clean_len: usize,
) -> Vec<(Vec<TextureBinding>, Arc<[crate::capture::BoundTexture]>)> {
    let words = [0x1111_2222, 0x3333_4444, 0, 0];
    let mut out = Vec::new();
    for i in 0..sets {
        let clean = ((8 + i * 40) * PAGE) as u32;
        let own = ((44 + i * 40) * PAGE) as u32;
        mem.bytes[clean as usize..clean as usize + clean_len].fill(3);
        mem.bytes[own as usize..own as usize + PAGE].fill(4);
        let bindings = vec![
            TextureBinding {
                unit: 0,
                addr: clean,
                words,
                from_precomputed: false,
            },
            TextureBinding {
                unit: 1,
                addr: own,
                words,
                from_precomputed: false,
            },
        ];
        let ctx = ctx_over(regs, vfp, mem);
        snaps.begin_scene();
        let mut list = Vec::new();
        for (unit, addr, len) in [(0, clean, clean_len), (1, own, PAGE)] {
            let pixels = snaps.get_or_read(&ctx, addr, len);
            let tex = crate::capture::BoundTexture {
                unit,
                base_format: 0x0c,
                swizzle: 0,
                tex_type: 3,
                width: 64,
                height: 64,
                stride: 256,
                faces: 1,
                face_bytes: len as u32,
                levels: 1,
                declared_levels: 1,
                data_addr: addr,
                pixels,
                pixels_id: 7,
                u_addr_mode: 0,
                v_addr_mode: 0,
                lod_bias: 0,
                lod_min: 0,
                min_filter: 0,
                mag_filter: 0,
                mip_filter: 0,
                gamma: 0,
                yuv_profile: 0,
            };
            snaps.decoded.insert(
                (addr, words),
                DecodedEntry {
                    res: Ok(tex.clone()),
                    snap: Some((addr, len)),
                    valid_scene: snaps.scene_seq,
                    stamp: snaps.proof_stamp((addr, len)),
                    used_frame: snaps.frame_seq,
                    palette: None,
                },
            );
            list.push(tex);
        }
        let list: Arc<[crate::capture::BoundTexture]> = list.into();
        let key = fold_set_key(9, &bindings);
        snaps.set_insert(key, 9, &bindings, list.clone());
        out.push((bindings, list));
    }
    out
}

/// A sampler-block span binding every binding at its unit.
fn sampler_span_of(bindings: &[TextureBinding]) -> Box<[u8]> {
    let mut span = vec![0u8; 16 * 24];
    for binding in bindings {
        let at = binding.unit as usize * 24;
        span[at..at + 4].copy_from_slice(&binding.addr.to_le_bytes());
        for (i, w) in binding.words.iter().enumerate() {
            span[at + 4 + i * 4..at + 8 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    span.into_boxed_slice()
}

/// Distinct sets in one job sharing a dependency compare its
/// range once: the set dedup cannot answer a different set,
/// but the shared range's verdict - same address, same held
/// buffer, same deferred scene - is the first compare's,
/// exactly as a repeat set takes its first outcome. The own
/// ranges still compare, both hits record, and the next
/// scene stamp-proves both sets.
#[test]
fn compare_dedups_a_range_shared_across_sets_in_a_job() {
    let mut mem = StampedMemory::new(128 * PAGE, Counters::default());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let sets = kept_sets_sharing_a_range(&mut mem, &mut snaps, &mut regs, &mut vfp, 2, 2 * PAGE);
    let snaps = Arc::new(Mutex::new(snaps));
    let lent = mem.lent();
    // Every range written identically: both sets decline
    // dirty and fall to the compare.
    mem.guest_store(8 * PAGE, 3);
    mem.guest_store(64 * PAGE, 4);
    mem.guest_store(66 * PAGE, 4);
    snaps.lock().unwrap().begin_scene();
    let tex: Vec<_> = sets
        .iter()
        .map(|(bindings, _)| {
            Some(Box::new(DeferredTextures {
                span: Some(sampler_span_of(bindings)),
                fheader: 9,
                want: 0,
                albedo: None,
                vert: None,
            }))
        })
        .collect();
    let mut job = StampJob::for_test(1, tex);
    let stats = StampStats::default();
    prove_stamp_job(
        &snaps,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    for (out, (_, list)) in job.out.iter().zip(&sets) {
        match out.as_ref().map(|t| &t.frag) {
            Some(TexSet::Hit(got)) => assert!(Arc::ptr_eq(got, list)),
            _ => panic!("every set answers its kept list"),
        }
    }
    let s = stats.snapshot();
    assert_eq!((s.misses, s.decline_dirty, s.compare_hits), (2, 2, 2));
    assert_eq!(
        s.compare_bytes,
        (3 * PAGE) as u64,
        "the shared range compares once, each own range once"
    );
    assert_eq!(s.compare_recorded, 2, "both hits record their stamps");
    assert_eq!(s.compare_range_dedup, 1, "one shared range answered twice");
    // The recorded stamps prove the next scene whole.
    snaps.lock().unwrap().begin_scene();
    let tex: Vec<_> = sets
        .iter()
        .map(|(bindings, _)| {
            Some(Box::new(DeferredTextures {
                span: Some(sampler_span_of(bindings)),
                fheader: 9,
                want: 0,
                albedo: None,
                vert: None,
            }))
        })
        .collect();
    let mut job = StampJob::for_test(2, tex);
    prove_stamp_job(
        &snaps,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    let s = stats.snapshot();
    assert_eq!((s.hits, s.compare_hits), (2, 2), "no second compare");
    assert_eq!(s.compare_bytes, (3 * PAGE) as u64);
}

/// A paletted set compare-proves over both its ranges: the
/// palette written identically proves, the palette changed
/// declines, and only the palette's dirty page compares.
#[test]
fn compare_proves_a_paletted_set_over_both_ranges() {
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    mem.bytes[12 * PAGE..13 * PAGE].fill(5);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let (addr, len, pal) = (binding.addr, 2 * PAGE, (12 * PAGE) as u32);
    let list = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        let indices = snaps.get_or_read(&ctx, addr, len);
        let palette = snaps.get_or_read(&ctx, pal, PAGE);
        let tex = crate::capture::BoundTexture {
            unit: 0,
            base_format: 0x0c,
            swizzle: 0,
            tex_type: 3,
            width: 64,
            height: 64,
            stride: 256,
            faces: 1,
            face_bytes: len as u32,
            levels: 1,
            declared_levels: 1,
            data_addr: addr,
            pixels: Arc::from(vec![7u8; len]),
            pixels_id: 7,
            u_addr_mode: 0,
            v_addr_mode: 0,
            lod_bias: 0,
            lod_min: 0,
            min_filter: 0,
            mag_filter: 0,
            mip_filter: 0,
            gamma: 0,
            yuv_profile: 0,
        };
        snaps.decoded.insert(
            (addr, binding.words),
            DecodedEntry {
                res: Ok(tex.clone()),
                snap: Some((addr, len)),
                valid_scene: snaps.scene_seq,
                stamp: snaps.proof_stamp((addr, len)),
                used_frame: snaps.frame_seq,
                palette: Some(PaletteDep {
                    snap: (pal, PAGE),
                    stamp: snaps.proof_stamp((pal, PAGE)),
                    used_frame: snaps.frame_seq,
                    indices,
                    palette,
                }),
            },
        );
        let list: Arc<[crate::capture::BoundTexture]> = vec![tex].into();
        let key = fold_set_key(9, std::slice::from_ref(&binding));
        snaps.set_insert(key, 9, std::slice::from_ref(&binding), list.clone());
        list
    };
    let snaps = Arc::new(Mutex::new(snaps));
    let lent = mem.lent();
    mem.guest_store(12 * PAGE, 5);
    snaps.lock().unwrap().begin_scene();
    let stats = StampStats::default();
    let mut job = StampJob::for_test(1, vec![deferred_tex(&binding, true)]);
    prove_stamp_job(
        &snaps,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    match job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag) {
        Some(TexSet::Hit(got)) => assert!(Arc::ptr_eq(got, &list)),
        _ => panic!("identical palette bytes must compare-prove"),
    }
    assert_eq!(stats.snapshot().compare_bytes, PAGE as u64);
    // The compare hit recorded both ranges' stamps, the
    // palette's beside the indices': the next scene
    // stamp-proves with no compare bytes, where recording
    // only the index dep would compare the palette again.
    snaps.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(2, vec![deferred_tex(&binding, true)]);
    prove_stamp_job(
        &snaps,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    match job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag) {
        Some(TexSet::Hit(got)) => assert!(Arc::ptr_eq(got, &list)),
        _ => panic!("the recorded palette stamp must prove the next scene"),
    }
    let s = stats.snapshot();
    assert_eq!((s.hits, s.compare_hits), (1, 1));
    assert_eq!(s.compare_bytes, PAGE as u64, "no second compare");
    mem.guest_store(12 * PAGE, 9);
    let mut job = StampJob::for_test(3, vec![deferred_tex(&binding, true)]);
    prove_stamp_job(
        &snaps,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    assert!(matches!(
        job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
        Some(TexSet::Miss(..))
    ));
    let s = stats.snapshot();
    assert_eq!((s.compare_hits, s.compare_declines), (1, 1));
}

/// Lent memory whose first borrow blocks until released:
/// the lock-order fixture for the compare.
struct BlockingCompareMemory {
    bytes: Vec<u8>,
    entered: std::sync::mpsc::Sender<()>,
    release: Mutex<std::sync::mpsc::Receiver<()>>,
    blocked: AtomicBool,
}

impl GuestMemory for BlockingCompareMemory {
    fn len(&self) -> usize {
        self.bytes.len()
    }
    fn note_stack_range(&self, _off: usize, _len: usize) {}
    fn read(&self, off: usize, buf: &mut [u8]) {
        buf.copy_from_slice(&self.bytes[off..off + buf.len()]);
    }
    fn write(&mut self, off: usize, bytes: &[u8]) {
        self.bytes[off..off + bytes.len()].copy_from_slice(bytes);
    }
    fn borrow(&self, off: usize, len: usize) -> Option<&[u8]> {
        if !self.blocked.swap(true, Ordering::SeqCst) {
            let _ = self.entered.send(());
            let _ = self.release.lock().unwrap().recv();
        }
        self.bytes.get(off..off.checked_add(len)?)
    }
    fn dirty_runs_since(
        &self,
        _off: usize,
        len: usize,
        _stamp: u8,
        out: &mut Vec<(usize, usize)>,
    ) -> Option<()> {
        out.push((0, len));
        Some(())
    }
}

/// Lent memory whose first borrow completes a stamp
/// landing: the overlap fixture for recording a compare
/// hit's stamp. The bytes are the kept set's own, the dirty
/// run is its first page, and the epoch is the stamped
/// memory's, so only the landing accounting differs.
struct LandingCompareMemory {
    bytes: Vec<u8>,
    epoch: Arc<AtomicU8>,
    activity: Cell<StampActivity>,
    protects: Cell<u32>,
}

impl GuestMemory for LandingCompareMemory {
    fn len(&self) -> usize {
        self.bytes.len()
    }
    fn note_stack_range(&self, _off: usize, _len: usize) {}
    fn read(&self, off: usize, buf: &mut [u8]) {
        buf.copy_from_slice(&self.bytes[off..off + buf.len()]);
    }
    fn write(&mut self, off: usize, bytes: &[u8]) {
        self.bytes[off..off + bytes.len()].copy_from_slice(bytes);
    }
    fn borrow(&self, off: usize, len: usize) -> Option<&[u8]> {
        // A stamper that overlapped the compare completes
        // inside it: it loaded its epoch before the compare
        // armed anything, so its stamp may sit under the one
        // the hit would record.
        let mut activity = self.activity.get();
        activity.completed += 1;
        self.activity.set(activity);
        self.bytes.get(off..off.checked_add(len)?)
    }
    fn dirty_runs_since(
        &self,
        _off: usize,
        _len: usize,
        _stamp: u8,
        out: &mut Vec<(usize, usize)>,
    ) -> Option<()> {
        out.push((0, PAGE));
        Some(())
    }
    fn protect_range(&self, _off: usize, _len: usize) {
        self.protects.set(self.protects.get() + 1);
    }
    fn dirty_epoch(&self) -> Option<u8> {
        Some(self.epoch.load(Ordering::SeqCst))
    }
    fn stamp_activity_range(&self, _off: usize, _len: usize) -> StampActivity {
        self.activity.get()
    }
}

/// A stamp landing overlapping the compare declines the
/// recording, not the hit: the kept list still answers the
/// ended scene, but no stamp is recorded over a landing
/// that may stamp under it, so the next scene compares the
/// dirty page again instead of stamp-proving over it.
#[test]
fn a_landing_overlapping_the_compare_records_no_stamp() {
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    mem.guest_store(8 * PAGE, 3);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let key = fold_set_key(9, std::slice::from_ref(&binding));
    let stamps = |st: &VitaState| {
        let s = st.texture_snapshots.lock().unwrap();
        (
            s.stamps.clone(),
            s.snapshot_sets
                .get(&key)
                .and_then(|e| e.deps.as_ref())
                .and_then(|deps| deps.first())
                .and_then(|dep| dep.stamp),
        )
    };
    let before = stamps(&st);
    let mut landing = LandingCompareMemory {
        bytes: mem.bytes.clone(),
        epoch: mem.epoch.clone(),
        activity: Cell::new(StampActivity::default()),
        protects: Cell::new(0),
    };
    let mut job = StampJob::for_test(1, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut landing, 0)),
        &mut job,
        &stats,
    );
    match job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag) {
        Some(TexSet::Hit(got)) => assert!(Arc::ptr_eq(got, &list), "the hit stands"),
        _ => panic!("a landing overlap must not decline the compare hit"),
    }
    assert_eq!(stats.snapshot().compare_hits, 1);
    assert_eq!(landing.protects.get(), 1, "the range was still armed first");
    assert_eq!(stamps(&st), before, "no stamp recorded over the landing");
    // And the next scene pays the compare again, proving no
    // stamp was left behind to prove it from.
    st.texture_snapshots.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(2, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    assert!(matches!(
        job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
        Some(TexSet::Hit(got)) if Arc::ptr_eq(got, &list)
    ));
    let s = stats.snapshot();
    assert_eq!(
        (s.hits, s.compare_hits),
        (0, 1),
        "compared again, not stamped"
    );
    assert_eq!(s.compare_bytes, PAGE as u64);
}

/// The compare holds no snapshot lock: while it is blocked
/// inside a borrow, a guest draw can take the lock.
#[test]
fn compare_releases_the_snapshot_lock() {
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    mem.guest_store(8 * PAGE, 3);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let mut bytes = vec![0u8; 64 * PAGE];
    bytes[8 * PAGE..10 * PAGE].fill(3);
    let mut blocking = BlockingCompareMemory {
        bytes,
        entered: entered_tx,
        release: Mutex::new(release_rx),
        blocked: AtomicBool::new(false),
    };
    let snaps = st.texture_snapshots.clone();
    let worker = std::thread::spawn(move || {
        let mut job = StampJob::for_test(1, vec![deferred_tex(&binding, true)]);
        prove_stamp_job(
            &snaps,
            &lent.handle(0),
            Some((&mut blocking, 0)),
            &mut job,
            &StampStats::default(),
        );
        job
    });
    entered_rx.recv().expect("compare entered its borrow");
    assert!(
        st.texture_snapshots.try_lock().is_ok(),
        "snapshot lock free during the compare"
    );
    release_tx.send(()).unwrap();
    let job = worker.join().expect("compare worker joins");
    match job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag) {
        Some(TexSet::Hit(got)) => assert!(Arc::ptr_eq(got, &list)),
        _ => panic!("released compare must prove"),
    }
}

/// Wait until the prover has picked every queued stamp job,
/// so a settle cannot help with it itself.
fn wait_stamp_picked(st: &VitaState) {
    for _ in 0..100_000 {
        if st.async_resolve.slot.lock().unwrap().stamp_queue.is_empty() {
            return;
        }
        std::thread::yield_now();
    }
    panic!("stamp worker picked the job");
}

/// End to end: a dirty-identical miss compare-proven on the
/// worker applies with zero guest-ladder miss builds, and
/// the settle line splits it from a ladder-proved miss.
#[test]
fn worker_compare_proof_applies_with_zero_miss_builds() {
    let _guard = attach_stamp_prover();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    mem.guest_store(8 * PAGE, 3);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let mut worker_bytes = vec![0u8; 64 * PAGE];
    worker_bytes[8 * PAGE..10 * PAGE].fill(3);
    let worker = std::thread::spawn(move || {
        let mut worker_mem = SliceMemory(&mut worker_bytes);
        run_stamp_prover(handles, lent.handle(0), Some((&mut worker_mem, 0)))
    });
    end_scene_with_deferred_draw(&mut st, &binding);
    wait_stamp_picked(&st);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_deferred_geometry(&ctx);
    }
    assert!(Arc::ptr_eq(&st.capture.scenes[0].draws[0].textures, &list));
    let settle = st.async_resolve.settle_stats();
    assert_eq!(
        (settle.miss_builds, settle.miss_proved, settle.miss_rebuilt),
        (0, 0, 0),
        "worker-proved miss records no miss build"
    );
    let s = st.async_resolve.stamp_stats();
    assert_eq!((s.hits, s.misses, s.compare_hits), (0, 1, 1));
    assert_eq!(
        s.compare_bytes,
        (2 * PAGE) as u64,
        "a backing with no dirty runs compares the whole range"
    );
    let report = settle.report(&s);
    assert!(report.contains("compare-hits 1.0/settle"), "{report}");
    st.async_resolve.stop();
    worker.join().expect("stamp worker stops");
}

/// A prover spawned without lent memory declines the compare
/// whole, counted, and the guest ladder proves the miss at
/// settle exactly as before the compare existed.
#[test]
fn prover_without_lent_memory_declines_compare_counted() {
    let _guard = attach_stamp_prover();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    mem.guest_store(8 * PAGE, 3);
    st.texture_snapshots.lock().unwrap().begin_scene();
    let handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let worker = std::thread::spawn(move || run_stamp_prover(handles, lent.handle(0), None));
    end_scene_with_deferred_draw(&mut st, &binding);
    wait_stamp_picked(&st);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_deferred_geometry(&ctx);
    }
    assert!(Arc::ptr_eq(&st.capture.scenes[0].draws[0].textures, &list));
    let settle = st.async_resolve.settle_stats();
    assert_eq!((settle.miss_builds, settle.miss_proved), (1, 1));
    let s = st.async_resolve.stamp_stats();
    assert_eq!((s.compare_hits, s.compare_no_lent), (0, 1));
    st.async_resolve.stop();
    worker.join().expect("stamp worker stops");
}

/// Compare bench, ignored, local synthetic: thirty-two
/// distinct 128 KiB sets a scene, each written identically
/// on one page. Old arm: stamp misses proven by the guest
/// ladder at apply. New arm: the same misses compare-proven
/// on the prover, apply answering hits. Run with
/// `--ignored --nocapture`; counts are asserted exact, times
/// are this host's, not a phone's.
#[test]
#[ignore]
fn settle_compare_bench() {
    use super::state_resolve::FinishMemo;
    const SETS: usize = 32;
    const LEN: usize = 32 * PAGE;
    for compare in [false, true] {
        let (mut prove_total, mut apply_total) =
            (std::time::Duration::ZERO, std::time::Duration::ZERO);
        for _ in 0..20 {
            let mut mem = StampedMemory::new(1400 * PAGE, Counters::default());
            let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
            let mut snaps = TextureSnapshots::new();
            let mut bindings = Vec::new();
            for i in 0..SETS {
                let addr = ((8 + i * 40) * PAGE) as u32;
                mem.bytes[addr as usize..addr as usize + LEN].fill(3);
                let key = fold_set_key(
                    9,
                    std::slice::from_ref(&TextureBinding {
                        unit: 0,
                        addr,
                        words: [0x1111_2222, 0x3333_4444, 0, 0],
                        from_precomputed: false,
                    }),
                );
                let (binding, _) = kept_set(
                    &mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, LEN, key, 9,
                );
                bindings.push(binding);
            }
            let mut st = VitaState::new(
                0,
                (1400 * PAGE) as u32,
                Box::new(DeterministicWorld::default()),
            );
            st.texture_snapshots = Arc::new(Mutex::new(snaps));
            let lent = mem.lent();
            for binding in &bindings {
                mem.guest_store(binding.addr as usize, 3);
            }
            st.texture_snapshots.lock().unwrap().begin_scene();
            let tex: Vec<_> = bindings.iter().map(|b| deferred_tex(b, true)).collect();
            let mut job = StampJob::for_test(1, tex);
            let stats = StampStats::default();
            let started = std::time::Instant::now();
            if compare {
                prove_stamp_job(
                    &st.texture_snapshots,
                    &lent.handle(0),
                    Some((&mut mem, 0)),
                    &mut job,
                    &stats,
                );
            } else {
                prove_stamp_job(
                    &st.texture_snapshots,
                    &lent.handle(0),
                    None,
                    &mut job,
                    &stats,
                );
            }
            prove_total += started.elapsed();
            let s = stats.snapshot();
            assert_eq!(s.misses, SETS as u64);
            if compare {
                assert_eq!(s.compare_hits, SETS as u64);
                assert_eq!(s.compare_bytes, (SETS * PAGE) as u64);
            } else {
                assert_eq!(s.compare_no_lent, SETS as u64);
            }
            let started = std::time::Instant::now();
            {
                let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
                let mut memo = FinishMemo::default();
                for out in job.out.into_iter().flatten() {
                    st.finish_textures(&ctx, out, &mut memo);
                }
            }
            apply_total += started.elapsed();
            let settle = st.async_resolve.settle_stats();
            if compare {
                assert_eq!(settle.miss_builds, 0);
            } else {
                assert_eq!(
                    (settle.miss_builds, settle.miss_proved),
                    (SETS as u64, SETS as u64)
                );
            }
        }
        eprintln!(
            "settle compare bench ({}): 20 scenes of {SETS} dirty-identical sets, prover {prove_total:?}, guest apply {apply_total:?}",
            if compare {
                "worker compare"
            } else {
                "apply ladder"
            }
        );
    }
}

/// A set repeated non-consecutively in one prover job
/// stamp-proves once: the guest ladder answers repeats from
/// `valid_scene` and the compare pass dedups its outcomes,
/// but the stamp pass rescanned every dependency of every
/// repeat draw - alternating materials, the ordinary draw
/// order, paid the full dirty scan, activity reads and
/// stamp inserts per draw. A repeat takes the first proof's
/// outcome, hit or miss, verified against the exact
/// bindings; the deferred scene's list is the same list
/// either way, and a miss still falls to the compare or the
/// ladder exactly as the first did.
#[test]
fn a_repeated_set_stamp_proves_once_a_job() {
    const LEN: usize = 32 * PAGE;
    let mut mem = StampedMemory::new(1400 * PAGE, Counters::default());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let mut bindings = Vec::new();
    let mut lists = Vec::new();
    for i in 0..2 {
        let addr = ((8 + i * 40) * PAGE) as u32;
        mem.bytes[addr as usize..addr as usize + LEN].fill(3);
        let key = fold_set_key(
            9,
            std::slice::from_ref(&TextureBinding {
                unit: 0,
                addr,
                words: [0x1111_2222, 0x3333_4444, 0, 0],
                from_precomputed: false,
            }),
        );
        let (binding, list) = kept_set(
            &mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, LEN, key, 9,
        );
        bindings.push(binding);
        lists.push(list);
    }
    let snaps = Arc::new(Mutex::new(snaps));
    let lent = mem.lent();
    // Clean repeats: two proofs for thirty-two draws, every
    // draw answering its own set's kept list.
    snaps.lock().unwrap().begin_scene();
    let tex: Vec<_> = (0..32)
        .map(|i| deferred_tex(&bindings[i % 2], true))
        .collect();
    let mut job = StampJob::for_test(1, tex);
    let stats = StampStats::default();
    prove_stamp_job(
        &snaps,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    for (i, out) in job.out.iter().enumerate() {
        match out.as_ref().map(|t| &t.frag) {
            Some(TexSet::Hit(list)) => {
                assert!(Arc::ptr_eq(list, &lists[i % 2]), "draw {i} kept list")
            }
            _ => panic!("draw {i} stamp-proves"),
        }
    }
    let s = stats.snapshot();
    assert_eq!(
        (s.hits, s.misses, s.stamp_dedup),
        (2, 0, 30),
        "one stamp proof a set a job"
    );
    // Dirty repeats with no lent memory to compare over: the
    // miss is remembered too, so the decline scan runs once
    // a set and every repeat still misses to the ladder.
    for binding in &bindings {
        mem.guest_store(binding.addr as usize, 3);
    }
    snaps.lock().unwrap().begin_scene();
    let tex: Vec<_> = (0..32)
        .map(|i| deferred_tex(&bindings[i % 2], true))
        .collect();
    let mut job = StampJob::for_test(2, tex);
    let stats = StampStats::default();
    prove_stamp_job(&snaps, &lent.handle(0), None, &mut job, &stats);
    assert!(
        job.out
            .iter()
            .all(|out| matches!(out.as_ref().map(|t| &t.frag), Some(TexSet::Miss(..)))),
        "every dirty repeat misses to the ladder"
    );
    let s = stats.snapshot();
    assert_eq!(
        (s.hits, s.misses, s.stamp_dedup, s.decline_dirty, s.compare_no_lent),
        (0, 2, 30, 2, 2),
        "one stamp decline a set a job"
    );
}

/// Distinct sets in one job sharing a dependency stamp-scan
/// it once: the set dedup cannot answer a different set and
/// the range dedup answers only the compare, but the shared
/// dep's clean scan - same range, same held buffer, same
/// deferred scene - is the first set's, on the recorded-epoch
/// terms a clean verdict transfers on. A dirty verdict
/// transfers only to a dep recorded at or under the epoch it
/// declined at, so the dirty half runs the sets newest-first.
#[test]
fn stamp_proof_dedups_a_dep_shared_across_sets_in_a_job() {
    const SETS: usize = 4;
    let mut mem = StampedMemory::new(256 * PAGE, Counters::default());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let sets = kept_sets_sharing_a_range(
        &mut mem,
        &mut snaps,
        &mut regs,
        &mut vfp,
        SETS,
        32 * PAGE,
    );
    let snaps = Arc::new(Mutex::new(snaps));
    let lent = mem.lent();
    let tex_of = |order: &[usize]| -> Vec<_> {
        order
            .iter()
            .map(|&i| {
                Some(Box::new(DeferredTextures {
                    span: Some(sampler_span_of(&sets[i].0)),
                    fheader: 9,
                    want: 0,
                    albedo: None,
                    vert: None,
                }))
            })
            .collect()
    };
    // Clean: the shared range scans once, each own range
    // once - five scans for four sets, not eight.
    snaps.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(1, tex_of(&[0, 1, 2, 3]));
    let stats = StampStats::default();
    prove_stamp_job(
        &snaps,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    for (out, (_, list)) in job.out.iter().zip(&sets) {
        match out.as_ref().map(|t| &t.frag) {
            Some(TexSet::Hit(got)) => assert!(Arc::ptr_eq(got, list)),
            _ => panic!("every set answers its kept list"),
        }
    }
    assert_eq!(
        lent.scans.load(Ordering::SeqCst),
        5,
        "shared dep scans once a job, own deps once each"
    );
    assert_eq!(stats.snapshot().stamp_dep_dedup, 3);
    // Dirty shared range, newest set first: its decline
    // answers the older-recorded sets behind it, one scan
    // whole, and every set still misses to the compare.
    mem.guest_store(8 * PAGE, 3);
    lent.scans.store(0, Ordering::SeqCst);
    snaps.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(2, tex_of(&[3, 2, 1, 0]));
    let stats = StampStats::default();
    prove_stamp_job(&snaps, &lent.handle(0), None, &mut job, &stats);
    assert!(
        job.out
            .iter()
            .all(|out| matches!(out.as_ref().map(|t| &t.frag), Some(TexSet::Miss(..)))),
        "every dirty set misses to the ladder"
    );
    assert_eq!(
        lent.scans.load(Ordering::SeqCst),
        1,
        "shared dirty dep declines once a job"
    );
    let s = stats.snapshot();
    assert_eq!((s.misses, s.decline_dirty, s.stamp_dep_dedup), (4, 4, 3));
}

/// A dependency the stamp proof proved clean in this job is
/// not run-scanned again by the compare the set's other
/// dependency fell to: the proof already scanned every page
/// of it, and the compare naming its dirty runs rescanned
/// them all to learn there are none, beside the landing
/// accounting either side. The clean verdict transfers on
/// the dep dedup's terms - same range, same held buffer,
/// same generation, recorded at or after the epoch it proved
/// clean since - and only while no landing has completed
/// over the range since the proof's own accounting read, so
/// a writer landing between the passes names its runs fresh
/// exactly as it did before.
#[test]
fn compare_does_not_rescan_a_dep_the_proof_proved_clean() {
    const SETS: usize = 4;
    let c = Counters::default();
    let mut mem = StampedMemory::new((16 + SETS * 40) * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let sets = kept_sets_clean_then_own(&mut mem, &mut snaps, &mut regs, &mut vfp, SETS, 32 * PAGE);
    let snaps = Arc::new(Mutex::new(snaps));
    let lent = mem.lent();
    // The second dependency of each set written identically:
    // the clean first dependency proves, the set declines
    // dirty on the second, and the compare decides it.
    for (bindings, _) in &sets {
        mem.guest_store(bindings[1].addr as usize, 4);
    }
    snaps.lock().unwrap().begin_scene();
    let tex: Vec<_> = sets
        .iter()
        .map(|(bindings, _)| {
            Some(Box::new(DeferredTextures {
                span: Some(sampler_span_of(bindings)),
                fheader: 9,
                want: 0,
                albedo: None,
                vert: None,
            }))
        })
        .collect();
    let mut job = StampJob::for_test(1, tex);
    let stats = StampStats::default();
    prove_stamp_job(
        &snaps,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    for (out, (_, list)) in job.out.iter().zip(&sets) {
        match out.as_ref().map(|t| &t.frag) {
            Some(TexSet::Hit(got)) => assert!(Arc::ptr_eq(got, list)),
            _ => panic!("every set answers its kept list"),
        }
    }
    assert_eq!(
        c.runs_scans.get(),
        SETS as u32,
        "only the dirty dependency of each set names its runs"
    );
    let s = stats.snapshot();
    assert_eq!(
        (s.misses, s.compare_hits, s.compare_recorded, s.compare_clean_dedup),
        (4, 4, 4, 4)
    );
    // The recording stands: the next scene stamp-proves every
    // set with no compare at all.
    snaps.lock().unwrap().begin_scene();
    let tex: Vec<_> = sets
        .iter()
        .map(|(bindings, _)| {
            Some(Box::new(DeferredTextures {
                span: Some(sampler_span_of(bindings)),
                fheader: 9,
                want: 0,
                albedo: None,
                vert: None,
            }))
        })
        .collect();
    let mut job = StampJob::for_test(2, tex);
    let stats = StampStats::default();
    prove_stamp_job(
        &snaps,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    assert!(
        job.out
            .iter()
            .all(|out| matches!(out.as_ref().map(|t| &t.frag), Some(TexSet::Hit(_)))),
        "every set stamp-proves the next scene"
    );
    assert_eq!(stats.snapshot().hits, SETS as u64);
}

/// A dependency the guest ladder's stamp proof proved clean
/// is not proved again by the ladder the set's other
/// dependency fell to: the proof already scanned every page
/// of it with the landing accounting either side, and the
/// per-binding ladder rescanned them all to answer the same
/// clean verdict, then the recapture read the stamp map
/// again over the stamp the proof had just recorded. The
/// clean prefix stands on its proof - the list holds the
/// very buffer that proof certified - and only the declined
/// dependency and those after it take the ladder. A changed
/// store into the clean dependency still kills the set, so
/// standing on the proof masks nothing.
#[test]
fn the_guest_ladder_does_not_reprove_its_clean_prefix() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(56 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let sets = kept_sets_clean_then_own(&mut mem, &mut snaps, &mut regs, &mut vfp, 1, 32 * PAGE);
    let (bindings, list) = &sets[0];
    let key = fold_set_key(9, bindings);
    // The second dependency written identically: the clean
    // first dependency proves, the set declines dirty on the
    // second, and the guest ladder decides it.
    mem.guest_store(bindings[1].addr as usize, 4);
    snaps.begin_scene();
    c.activity_reads.set(0);
    c.runs_scans.set(0);
    let got = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.set_validated(&ctx, key, 9, bindings)
    }
    .expect("the ladder proves the dirty-but-identical set");
    assert!(Arc::ptr_eq(&got, list));
    assert_eq!(
        c.activity_reads.get(),
        6,
        "the clean prefix is proved once, not once a pass, and the fallen dep is not reproved"
    );
    assert_eq!(c.runs_scans.get(), 1, "only the dirty dependency names its runs");
    // A changed store into the clean dependency still kills
    // the set on the next scene.
    mem.guest_store(bindings[0].addr as usize, 9);
    snaps.begin_scene();
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    assert!(
        snaps.set_validated(&ctx, key, 9, bindings).is_none(),
        "changed bytes in the clean prefix kill the set"
    );
}

/// A dependency the guest ladder's stamp proof declined
/// dirty is not scanned twice more by the ladder it fell
/// to: the per-binding proof re-ran the same scan on the
/// same stamp and buffer to decline dirty again, and the
/// re-read then scanned a third time to learn the range
/// was touched before naming its dirty runs - the one
/// scan that decides the bytes. The fallen dependency
/// goes straight to that runs scan, on the proof's own
/// verdict where the decode carries the proof's exact
/// inputs. A changed store into it still kills the set,
/// and the stamp the ladder recaptures still proves the
/// next scene clean, so standing on the verdict masks
/// nothing and records nothing less.
#[test]
fn the_guest_ladder_scans_a_fallen_dependency_once() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(56 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let sets = kept_sets_clean_then_own(&mut mem, &mut snaps, &mut regs, &mut vfp, 1, 32 * PAGE);
    let (bindings, list) = &sets[0];
    let key = fold_set_key(9, bindings);
    // The second dependency written identically: the clean
    // first dependency proves, the set declines dirty on
    // the second, and the guest ladder decides it.
    mem.guest_store(bindings[1].addr as usize, 4);
    snaps.begin_scene();
    c.activity_reads.set(0);
    c.runs_scans.set(0);
    c.dirty_scans.set(0);
    let got = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.set_validated(&ctx, key, 9, bindings)
    }
    .expect("the ladder proves the dirty-but-identical set");
    assert!(Arc::ptr_eq(&got, list));
    assert_eq!(
        (c.activity_reads.get(), c.dirty_scans.get(), c.runs_scans.get()),
        (6, 2, 1),
        "each dependency is proof-scanned once; the fallen one then names its runs"
    );
    // The recaptured stamp proves the next scene clean
    // with no runs scan at all.
    snaps.begin_scene();
    c.activity_reads.set(0);
    c.runs_scans.set(0);
    c.dirty_scans.set(0);
    let got = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.set_validated(&ctx, key, 9, bindings)
    }
    .expect("the recaptured stamp proves the set");
    assert!(Arc::ptr_eq(&got, list));
    assert_eq!(
        (c.activity_reads.get(), c.dirty_scans.get(), c.runs_scans.get()),
        (4, 2, 0),
        "the next scene is two clean proofs and nothing else"
    );
    // A changed store into the fallen dependency still
    // kills the set.
    mem.guest_store(bindings[1].addr as usize, 9);
    snaps.begin_scene();
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    assert!(
        snaps.set_validated(&ctx, key, 9, bindings).is_none(),
        "changed bytes in the fallen dependency kill the set"
    );
}

/// Guest-ladder bench, ignored, local synthetic: fifty
/// scenes of thirty-two sets, one 128 KiB dependency a
/// set re-dirtied identically every scene, each set
/// decided by the guest ladder. Counts printed, not
/// asserted, so the same bench runs before and after the
/// fallen-dependency change; times are this host's, not
/// a phone's.
#[test]
#[ignore]
fn guest_ladder_fallen_dep_bench() {
    const SETS: usize = 32;
    const SCENES: usize = 50;
    const LEN: usize = 32 * PAGE;
    let c = Counters::default();
    let mut mem = StampedMemory::new((16 + SETS * 40) * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let words = [0x1111_2222, 0x3333_4444, 0, 0];
    let mut sets = Vec::new();
    for i in 0..SETS {
        let addr = ((8 + i * 40) * PAGE) as u32;
        mem.bytes[addr as usize..addr as usize + LEN].fill(4);
        let bindings = vec![TextureBinding {
            unit: 0,
            addr,
            words,
            from_precomputed: false,
        }];
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        let pixels = snaps.get_or_read(&ctx, addr, LEN);
        let tex = crate::capture::BoundTexture {
            unit: 0,
            base_format: 0x0c,
            swizzle: 0,
            tex_type: 3,
            width: 64,
            height: 64,
            stride: 256,
            faces: 1,
            face_bytes: LEN as u32,
            levels: 1,
            declared_levels: 1,
            data_addr: addr,
            pixels,
            pixels_id: 7,
            u_addr_mode: 0,
            v_addr_mode: 0,
            lod_bias: 0,
            lod_min: 0,
            min_filter: 0,
            mag_filter: 0,
            mip_filter: 0,
            gamma: 0,
            yuv_profile: 0,
        };
        snaps.decoded.insert(
            (addr, words),
            DecodedEntry {
                res: Ok(tex.clone()),
                snap: Some((addr, LEN)),
                valid_scene: snaps.scene_seq,
                stamp: snaps.proof_stamp((addr, LEN)),
                used_frame: snaps.frame_seq,
                palette: None,
            },
        );
        let list: Arc<[crate::capture::BoundTexture]> = vec![tex].into();
        snaps.set_insert(fold_set_key(9, &bindings), 9, &bindings, list.clone());
        sets.push((bindings, list));
    }
    c.activity_reads.set(0);
    c.runs_scans.set(0);
    c.dirty_scans.set(0);
    let started = std::time::Instant::now();
    for _ in 0..SCENES {
        for (bindings, _) in &sets {
            mem.guest_store(bindings[0].addr as usize, 4);
        }
        snaps.begin_scene();
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        for (bindings, list) in &sets {
            let got = snaps
                .set_validated(&ctx, fold_set_key(9, bindings), 9, bindings)
                .expect("the ladder proves every set");
            assert!(Arc::ptr_eq(&got, list));
        }
    }
    eprintln!(
        "guest ladder fallen dep bench (local synthetic): {SCENES} scenes of {SETS} sets, one 128 KiB dep re-dirtied identically, ladder {:?}, activity reads {}, dirty scans {}, runs scans {}",
        started.elapsed(),
        c.activity_reads.get(),
        c.dirty_scans.get(),
        c.runs_scans.get()
    );
}

/// Guest-ladder bench, ignored, local synthetic: fifty
/// scenes of thirty-two sets, a clean 128 KiB dependency
/// beside a page re-dirtied identically every scene, each
/// set decided by the guest ladder. Counts printed, not
/// asserted, so the same bench runs before and after the
/// clean-prefix change; times are this host's, not a
/// phone's.
#[test]
#[ignore]
fn guest_ladder_clean_prefix_bench() {
    const SETS: usize = 32;
    const SCENES: usize = 50;
    let c = Counters::default();
    let mut mem = StampedMemory::new((16 + SETS * 40) * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let sets = kept_sets_clean_then_own(&mut mem, &mut snaps, &mut regs, &mut vfp, SETS, 32 * PAGE);
    c.activity_reads.set(0);
    c.runs_scans.set(0);
    let started = std::time::Instant::now();
    for _ in 0..SCENES {
        for (bindings, _) in &sets {
            mem.guest_store(bindings[1].addr as usize, 4);
        }
        snaps.begin_scene();
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        for (bindings, list) in &sets {
            let got = snaps
                .set_validated(&ctx, fold_set_key(9, bindings), 9, bindings)
                .expect("the ladder proves every set");
            assert!(Arc::ptr_eq(&got, list));
        }
    }
    eprintln!(
        "guest ladder clean prefix bench (local synthetic): {SCENES} scenes of {SETS} sets, clean 128 KiB dep beside a dirty page, ladder {:?}, activity reads {}, runs scans {}",
        started.elapsed(),
        c.activity_reads.get(),
        c.runs_scans.get()
    );
}

/// An equal dependency beside a changed one records the
/// stamp its compare earned even though the set declines:
/// the compare proved its dirty run identical, armed before
/// it was read with the landing accounting quiescent across
/// it, exactly the terms a hit records on - but the changed
/// sibling took the whole verdict to the ladder and the
/// equal range's recording was discarded with it, so the
/// next scene stamp-declined it dirty and compared the same
/// run again. Recording it leaves the changed range's
/// verdict, the entry and the miss exactly as they were; a
/// later changed store into the recorded range still
/// misses, so the recording masks nothing.
#[test]
fn a_declined_compare_records_its_equal_siblings() {
    const SETS: usize = 4;
    let c = Counters::default();
    let mut mem = StampedMemory::new((16 + SETS * 40) * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let sets = kept_sets_clean_then_own(&mut mem, &mut snaps, &mut regs, &mut vfp, SETS, 32 * PAGE);
    let snaps = Arc::new(Mutex::new(snaps));
    let lent = mem.lent();
    let tex_of = |sets: &[(Vec<TextureBinding>, Arc<[crate::capture::BoundTexture]>)]| {
        sets.iter()
            .map(|(bindings, _)| {
                Some(Box::new(DeferredTextures {
                    span: Some(sampler_span_of(bindings)),
                    fheader: 9,
                    want: 0,
                    albedo: None,
                    vert: None,
                }))
            })
            .collect::<Vec<_>>()
    };
    // First dependency written identically, second changed:
    // the compare proves the first equal, declines on the
    // second, and the miss carries the changed range.
    for (bindings, _) in &sets {
        mem.guest_store(bindings[0].addr as usize, 3);
        mem.guest_store(bindings[1].addr as usize, 9);
    }
    snaps.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(1, tex_of(&sets));
    let stats = StampStats::default();
    prove_stamp_job(
        &snaps,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    for (out, (bindings, _)) in job.out.iter().zip(&sets) {
        match out.as_ref().map(|t| &t.frag) {
            Some(TexSet::Miss(_, _, changed)) => {
                assert_eq!(changed.len(), 1);
                assert_eq!(changed[0].range, (bindings[1].addr, PAGE));
            }
            _ => panic!("every set declines on its changed dependency"),
        }
    }
    let s = stats.snapshot();
    assert_eq!(
        (
            s.compare_hits,
            s.compare_declines,
            s.compare_changed,
            s.compare_sibling_recorded
        ),
        (0, SETS as u64, SETS as u64, SETS as u64)
    );
    // The changed dependency restored identically: the equal
    // sibling stamp-proves clean from the recording the
    // declined compare left, so only the restored range
    // names its runs and compares.
    for (bindings, _) in &sets {
        mem.guest_store(bindings[1].addr as usize, 4);
    }
    snaps.lock().unwrap().begin_scene();
    let runs_before = c.runs_scans.get();
    let mut job = StampJob::for_test(2, tex_of(&sets));
    let stats = StampStats::default();
    prove_stamp_job(
        &snaps,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    for (out, (_, list)) in job.out.iter().zip(&sets) {
        match out.as_ref().map(|t| &t.frag) {
            Some(TexSet::Hit(got)) => assert!(Arc::ptr_eq(got, list)),
            _ => panic!("every set answers its kept list"),
        }
    }
    assert_eq!(
        c.runs_scans.get() - runs_before,
        SETS as u32,
        "only the restored dependency of each set names its runs"
    );
    let s = stats.snapshot();
    assert_eq!(
        (s.compare_hits, s.compare_recorded, s.compare_clean_dedup),
        (SETS as u64, SETS as u64, SETS as u64)
    );
    assert_eq!(s.compare_bytes, (SETS * PAGE) as u64);
    // A changed store into the recorded sibling is not
    // masked by its recording.
    for (bindings, _) in &sets {
        mem.guest_store(bindings[0].addr as usize, 0xAB);
    }
    snaps.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(3, tex_of(&sets));
    let stats = StampStats::default();
    prove_stamp_job(
        &snaps,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    assert!(
        job.out
            .iter()
            .all(|out| matches!(out.as_ref().map(|t| &t.frag), Some(TexSet::Miss(..)))),
        "a changed store after the sibling recording misses"
    );
    assert_eq!(stats.snapshot().compare_changed, SETS as u64);
}

/// Declined-compare sibling bench, ignored, local
/// synthetic: thirty-two sets alternating a declined scene
/// (first dependency written identically, second changed)
/// with a restored scene (second written back identically),
/// so every other scene re-decides the equal sibling the
/// declined compare proved. Run scans and compare bytes
/// asserted exact, times this host's, not a phone's.
#[test]
#[ignore]
fn declined_compare_sibling_bench() {
    const SETS: usize = 32;
    const CYCLES: usize = 25;
    let c = Counters::default();
    let mut mem = StampedMemory::new((16 + SETS * 40) * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let sets = kept_sets_clean_then_own(&mut mem, &mut snaps, &mut regs, &mut vfp, SETS, 32 * PAGE);
    let snaps = Arc::new(Mutex::new(snaps));
    let lent = mem.lent();
    let stats = StampStats::default();
    let started = std::time::Instant::now();
    for cycle in 0..CYCLES {
        for (bindings, _) in &sets {
            mem.guest_store(bindings[0].addr as usize, 3);
            mem.guest_store(bindings[1].addr as usize, 9);
        }
        snaps.lock().unwrap().begin_scene();
        let tex: Vec<_> = sets
            .iter()
            .map(|(bindings, _)| {
                Some(Box::new(DeferredTextures {
                    span: Some(sampler_span_of(bindings)),
                    fheader: 9,
                    want: 0,
                    albedo: None,
                    vert: None,
                }))
            })
            .collect();
        let mut job = StampJob::for_test(2 * cycle as u64 + 1, tex);
        prove_stamp_job(
            &snaps,
            &lent.handle(0),
            Some((&mut mem, 0)),
            &mut job,
            &stats,
        );
        assert!(
            job.out
                .iter()
                .all(|out| matches!(out.as_ref().map(|t| &t.frag), Some(TexSet::Miss(..))))
        );
        for (bindings, _) in &sets {
            mem.guest_store(bindings[1].addr as usize, 4);
        }
        snaps.lock().unwrap().begin_scene();
        let tex: Vec<_> = sets
            .iter()
            .map(|(bindings, _)| {
                Some(Box::new(DeferredTextures {
                    span: Some(sampler_span_of(bindings)),
                    fheader: 9,
                    want: 0,
                    albedo: None,
                    vert: None,
                }))
            })
            .collect();
        let mut job = StampJob::for_test(2 * cycle as u64 + 2, tex);
        prove_stamp_job(
            &snaps,
            &lent.handle(0),
            Some((&mut mem, 0)),
            &mut job,
            &stats,
        );
        assert!(
            job.out
                .iter()
                .all(|out| matches!(out.as_ref().map(|t| &t.frag), Some(TexSet::Hit(_))))
        );
    }
    let s = stats.snapshot();
    eprintln!(
        "declined compare sibling bench (local synthetic): {CYCLES} cycles of {SETS} sets, declined then restored, prover {:?}, runs scans {}, compare bytes {}, compare changed {}, compare hits {}",
        started.elapsed(),
        c.runs_scans.get(),
        s.compare_bytes,
        s.compare_changed,
        s.compare_hits
    );
    assert_eq!(s.compare_changed, (SETS * CYCLES) as u64);
    assert_eq!(s.compare_hits, (SETS * CYCLES) as u64);
    // Per cycle a set names runs for both dependencies in
    // the declined scene and only the restored one after
    // it, comparing one dirty page each time.
    assert_eq!(c.runs_scans.get(), (3 * SETS * CYCLES) as u32);
    assert_eq!(s.compare_bytes, (3 * SETS * CYCLES * PAGE) as u64);
}

/// Clean-dep compare bench, ignored, local synthetic:
/// thirty-two sets a scene, each a clean 128 KiB dependency
/// beside a page written identically, re-dirtied every scene
/// so every scene stamp-proves the clean dependency, declines
/// on the written one and compare-proves the set. Run scans
/// asserted exact, times this host's, not a phone's.
#[test]
#[ignore]
fn clean_dep_compare_bench() {
    const SETS: usize = 32;
    const SCENES: usize = 50;
    let c = Counters::default();
    let mut mem = StampedMemory::new((16 + SETS * 40) * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let sets = kept_sets_clean_then_own(&mut mem, &mut snaps, &mut regs, &mut vfp, SETS, 32 * PAGE);
    let snaps = Arc::new(Mutex::new(snaps));
    let lent = mem.lent();
    let stats = StampStats::default();
    let started = std::time::Instant::now();
    for scene in 0..SCENES {
        for (bindings, _) in &sets {
            mem.guest_store(bindings[1].addr as usize, 4);
        }
        snaps.lock().unwrap().begin_scene();
        let tex: Vec<_> = sets
            .iter()
            .map(|(bindings, _)| {
                Some(Box::new(DeferredTextures {
                    span: Some(sampler_span_of(bindings)),
                    fheader: 9,
                    want: 0,
                    albedo: None,
                    vert: None,
                }))
            })
            .collect();
        let mut job = StampJob::for_test(scene as u64 + 1, tex);
        prove_stamp_job(
            &snaps,
            &lent.handle(0),
            Some((&mut mem, 0)),
            &mut job,
            &stats,
        );
        assert!(
            job.out
                .iter()
                .all(|out| matches!(out.as_ref().map(|t| &t.frag), Some(TexSet::Hit(_))))
        );
    }
    let s = stats.snapshot();
    eprintln!(
        "clean dep compare bench (local synthetic): {SCENES} scenes of {SETS} sets, clean 128 KiB dep beside a dirty page, prover {:?}, runs scans {}, compare hits {}, compare bytes {}",
        started.elapsed(),
        c.runs_scans.get(),
        s.compare_hits,
        s.compare_bytes
    );
    assert_eq!(s.compare_hits, (SETS * SCENES) as u64);
}

/// Shared-dep stamp bench, ignored, local synthetic:
/// thirty-two clean sets sharing one 128 KiB range, each
/// with its own page, one job a scene. Scans asserted
/// exact, times this host's, not a phone's.
#[test]
#[ignore]
fn shared_dep_stamp_bench() {
    const SETS: usize = 32;
    const SCENES: usize = 200;
    let mut mem = StampedMemory::new(256 * PAGE, Counters::default());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let sets = kept_sets_sharing_a_range(
        &mut mem,
        &mut snaps,
        &mut regs,
        &mut vfp,
        SETS,
        32 * PAGE,
    );
    let snaps = Arc::new(Mutex::new(snaps));
    let lent = mem.lent();
    let stats = StampStats::default();
    let started = std::time::Instant::now();
    for scene in 0..SCENES {
        snaps.lock().unwrap().begin_scene();
        let tex: Vec<_> = sets
            .iter()
            .map(|(bindings, _)| {
                Some(Box::new(DeferredTextures {
                    span: Some(sampler_span_of(bindings)),
                    fheader: 9,
                    want: 0,
                    albedo: None,
                    vert: None,
                }))
            })
            .collect();
        let mut job = StampJob::for_test(scene as u64 + 1, tex);
        prove_stamp_job(
            &snaps,
            &lent.handle(0),
            Some((&mut mem, 0)),
            &mut job,
            &stats,
        );
        assert!(
            job.out
                .iter()
                .all(|out| matches!(out.as_ref().map(|t| &t.frag), Some(TexSet::Hit(_))))
        );
    }
    let s = stats.snapshot();
    eprintln!(
        "shared dep stamp bench (local synthetic): {SCENES} scenes of {SETS} clean sets sharing a 128 KiB dep, prover {:?}, scans {}, stamp hits {}, stamp dep dedup {}",
        started.elapsed(),
        lent.scans.load(Ordering::SeqCst),
        s.hits,
        s.stamp_dep_dedup
    );
    assert_eq!(lent.scans.load(Ordering::SeqCst), (SCENES * (SETS + 1)) as u32);
}

/// Repeated-set bench, ignored, local synthetic: fifty
/// scenes of 512 draws cycling thirty-two clean 128 KiB
/// sets, the alternating-material shape. Counts printed,
/// not asserted, so the same bench runs before and after a
/// dedup change; times are this host's, not a phone's.
#[test]
#[ignore]
fn repeated_set_stamp_bench() {
    const SETS: usize = 32;
    const DRAWS: usize = 512;
    const LEN: usize = 32 * PAGE;
    const SCENES: usize = 50;
    let mut mem = StampedMemory::new(1400 * PAGE, Counters::default());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let mut bindings = Vec::new();
    for i in 0..SETS {
        let addr = ((8 + i * 40) * PAGE) as u32;
        mem.bytes[addr as usize..addr as usize + LEN].fill(3);
        let key = fold_set_key(
            9,
            std::slice::from_ref(&TextureBinding {
                unit: 0,
                addr,
                words: [0x1111_2222, 0x3333_4444, 0, 0],
                from_precomputed: false,
            }),
        );
        let (binding, _) = kept_set(
            &mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, LEN, key, 9,
        );
        bindings.push(binding);
    }
    let snaps = Arc::new(Mutex::new(snaps));
    let lent = mem.lent();
    let stats = StampStats::default();
    let mut prove_total = std::time::Duration::ZERO;
    for scene in 0..SCENES {
        snaps.lock().unwrap().begin_scene();
        let tex: Vec<_> = (0..DRAWS)
            .map(|i| deferred_tex(&bindings[i % SETS], true))
            .collect();
        let mut job = StampJob::for_test(scene as u64 + 1, tex);
        let started = std::time::Instant::now();
        prove_stamp_job(
            &snaps,
            &lent.handle(0),
            Some((&mut mem, 0)),
            &mut job,
            &stats,
        );
        prove_total += started.elapsed();
        assert!(
            job.out
                .iter()
                .all(|out| matches!(out.as_ref().map(|t| &t.frag), Some(TexSet::Hit(_))))
        );
    }
    let s = stats.snapshot();
    eprintln!(
        "repeated set stamp bench (local synthetic): {SCENES} scenes of {DRAWS} draws cycling {SETS} clean sets, prover {prove_total:?}, stamp hits {}, misses {}, stamp dedup {}",
        s.hits, s.misses, s.stamp_dedup
    );
}

/// Shared-range compare bench, ignored, local synthetic:
/// thirty-two sets sharing one dirty-identical 128 KiB
/// range, each with its own dirty page, re-dirtied every
/// scene so every scene compare-proves. Counts printed and
/// asserted exact, times are this host's, not a phone's.
#[test]
#[ignore]
fn shared_range_compare_bench() {
    const SETS: usize = 32;
    const LEN: usize = 32 * PAGE;
    const SCENES: usize = 50;
    let mut mem = StampedMemory::new(256 * PAGE, Counters::default());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let sets = kept_sets_sharing_a_range(&mut mem, &mut snaps, &mut regs, &mut vfp, SETS, LEN);
    let snaps = Arc::new(Mutex::new(snaps));
    let lent = mem.lent();
    let stats = StampStats::default();
    let started = std::time::Instant::now();
    for scene in 0..SCENES {
        for page in 0..32 {
            mem.guest_store((8 + page) * PAGE, 3);
        }
        for i in 0..SETS {
            mem.guest_store((64 + i * 2) * PAGE, 4);
        }
        snaps.lock().unwrap().begin_scene();
        let tex: Vec<_> = sets
            .iter()
            .map(|(bindings, _)| {
                Some(Box::new(DeferredTextures {
                    span: Some(sampler_span_of(bindings)),
                    fheader: 9,
                    want: 0,
                    albedo: None,
                    vert: None,
                }))
            })
            .collect();
        let mut job = StampJob::for_test(scene as u64 + 1, tex);
        prove_stamp_job(
            &snaps,
            &lent.handle(0),
            Some((&mut mem, 0)),
            &mut job,
            &stats,
        );
        assert!(
            job.out
                .iter()
                .all(|out| matches!(out.as_ref().map(|t| &t.frag), Some(TexSet::Hit(_))))
        );
    }
    let s = stats.snapshot();
    eprintln!(
        "shared range compare bench (local synthetic): {SCENES} scenes of {SETS} sets sharing a dirty-identical 128 KiB range in {:?}, compare hits {}, compare bytes {}, arm spans {}, range dedup {}",
        started.elapsed(),
        s.compare_hits,
        s.compare_bytes,
        s.compare_arm_spans,
        s.compare_range_dedup
    );
    assert_eq!(s.compare_hits, (SETS * SCENES) as u64);
    assert_eq!(
        s.compare_bytes,
        (SCENES * (LEN + SETS * PAGE)) as u64,
        "the shared range compares once a scene, each own page once"
    );
    assert_eq!(s.compare_range_dedup, (SCENES * (SETS - 1)) as u64);
}

/// Compare-record bench, ignored, local synthetic: the
/// same thirty-two dirty-identical 128 KiB sets proved over
/// fifty scenes. The first scene compare-proves each set;
/// a compare hit that records its stamp leaves the other
/// forty-nine to stamp-prove at zero compare bytes, where
/// the marks-free compare paid one dirty page per set per
/// scene for ever. Run with `--ignored --nocapture`;
/// counts are asserted exact, times are this host's, not a
/// phone's.
#[test]
#[ignore]
fn compare_record_bench() {
    const SETS: usize = 32;
    const LEN: usize = 32 * PAGE;
    const SCENES: usize = 50;
    let mut mem = StampedMemory::new(1400 * PAGE, Counters::default());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let mut bindings = Vec::new();
    for i in 0..SETS {
        let addr = ((8 + i * 40) * PAGE) as u32;
        mem.bytes[addr as usize..addr as usize + LEN].fill(3);
        let key = fold_set_key(
            9,
            std::slice::from_ref(&TextureBinding {
                unit: 0,
                addr,
                words: [0x1111_2222, 0x3333_4444, 0, 0],
                from_precomputed: false,
            }),
        );
        let (binding, _) = kept_set(
            &mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, LEN, key, 9,
        );
        bindings.push(binding);
    }
    let snaps = Arc::new(Mutex::new(snaps));
    let lent = mem.lent();
    for binding in &bindings {
        mem.guest_store(binding.addr as usize, 3);
    }
    let stats = StampStats::default();
    let started = std::time::Instant::now();
    for scene in 0..SCENES {
        snaps.lock().unwrap().begin_scene();
        let tex: Vec<_> = bindings.iter().map(|b| deferred_tex(b, true)).collect();
        let mut job = StampJob::for_test(scene as u64 + 1, tex);
        prove_stamp_job(
            &snaps,
            &lent.handle(0),
            Some((&mut mem, 0)),
            &mut job,
            &stats,
        );
        for out in &job.out {
            assert!(matches!(
                out.as_ref().map(|t| &t.frag),
                Some(TexSet::Hit(_))
            ));
        }
    }
    let s = stats.snapshot();
    eprintln!(
        "compare record bench (local synthetic): {SCENES} scenes of {SETS} dirty-identical sets in {:?}, stamp hits {}, compare hits {}, compare bytes {}",
        started.elapsed(),
        s.hits,
        s.compare_hits,
        s.compare_bytes
    );
    assert_eq!(s.compare_hits, SETS as u64, "one compare per set, ever");
    assert_eq!(s.hits, (SETS * (SCENES - 1)) as u64);
    assert_eq!(s.compare_bytes, (SETS * PAGE) as u64);
}

/// 535-range compare bench, ignored, local synthetic: the
/// logged frame's range count, each a 128 KiB texture
/// written identically on one page. The first scene
/// compare-proves every range and records; the rest
/// stamp-prove. Arm pages are the re-arming split: one
/// dirty page a range, where arming whole ranges paid
/// thirty-two. Run with `--ignored --nocapture`; counts
/// are asserted exact, times are this host's.
#[test]
#[ignore]
fn compare_535_ranges_bench() {
    const SETS: usize = 535;
    const LEN: usize = 32 * PAGE;
    const SCENES: usize = 20;
    let mut mem = StampedMemory::new(21_500 * PAGE, Counters::default());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let mut bindings = Vec::new();
    let mut keys = Vec::new();
    for i in 0..SETS {
        let addr = ((8 + i * 40) * PAGE) as u32;
        mem.bytes[addr as usize..addr as usize + LEN].fill(3);
        let binding = TextureBinding {
            unit: 0,
            addr,
            words: [0x1111_2222, 0x3333_4444, 0, 0],
            from_precomputed: false,
        };
        let key = fold_set_key(9, std::slice::from_ref(&binding));
        let (binding, _) = kept_set(
            &mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, LEN, key, 9,
        );
        bindings.push(binding);
        keys.push(key);
    }
    let lent = mem.lent();
    // Establishing 535 sets scene by scene burns the epoch
    // byte several times over; a real frame's sets were
    // proven together last frame, so refresh every stamp
    // to one armed epoch before the dirty writes.
    snaps.begin_scene();
    snaps.arm_scene_stamp_map(&lent, 0);
    let stamp = (snaps.scene_stamp, snaps.stamp_generation);
    for (binding, key) in bindings.iter().zip(&keys) {
        snaps.stamps.insert((binding.addr, LEN), stamp.0);
        if let Some(e) = snaps.decoded.get_mut(&(binding.addr, binding.words)) {
            e.stamp = Some(stamp);
        }
        if let Some(deps) = snaps
            .snapshot_sets
            .get_mut(key)
            .and_then(|e| e.deps.as_mut())
        {
            deps[0].stamp = Some(stamp);
        }
        mem.guest_store(binding.addr as usize, 3);
    }
    let snaps = Arc::new(Mutex::new(snaps));
    let stats = StampStats::default();
    let started = std::time::Instant::now();
    for scene in 0..SCENES {
        snaps.lock().unwrap().begin_scene();
        let tex: Vec<_> = bindings.iter().map(|b| deferred_tex(b, true)).collect();
        let mut job = StampJob::for_test(scene as u64 + 1, tex);
        prove_stamp_job(
            &snaps,
            &lent.handle(0),
            Some((&mut mem, 0)),
            &mut job,
            &stats,
        );
        for out in &job.out {
            assert!(matches!(
                out.as_ref().map(|t| &t.frag),
                Some(TexSet::Hit(_))
            ));
        }
    }
    let s = stats.snapshot();
    eprintln!(
        "compare 535 ranges bench (local synthetic): {SCENES} scenes of {SETS} dirty-identical 128KiB ranges in {:?}, stamp hits {}, compare hits {}, recorded {}, compare bytes {}, arm spans {}, arm pages {}",
        started.elapsed(),
        s.hits,
        s.compare_hits,
        s.compare_recorded,
        s.compare_bytes,
        s.compare_arm_spans,
        s.compare_arm_pages
    );
    assert_eq!(s.compare_hits, SETS as u64, "one compare per range, ever");
    assert_eq!(s.compare_recorded, SETS as u64);
    assert_eq!(s.compare_record_skipped, 0);
    assert_eq!(s.hits, (SETS * (SCENES - 1)) as u64);
    assert_eq!(s.compare_bytes, (SETS * PAGE) as u64);
    assert_eq!(s.compare_ranges, SETS as u64);
    assert_eq!(s.compare_arm_spans, SETS as u64);
    assert_eq!(
        s.compare_arm_pages, SETS as u64,
        "one dirty page armed a range, not its thirty-two"
    );
}

/// 535-range compare-record bench, ignored, local
/// synthetic: the logged frame's range count, each a
/// 128 KiB texture written identically on one page
/// EVERY scene, so every scene pays the stamp decline,
/// the plan, the dirty-run compare and the recording
/// verify - the phone compare's per-present shape. Run
/// with `--ignored --nocapture`; counts are asserted
/// exact, times are this host's.
#[test]
#[ignore]
fn compare_record_535_bench() {
    const SETS: usize = 535;
    const LEN: usize = 32 * PAGE;
    const SCENES: usize = 50;
    let mut mem = StampedMemory::new(21_500 * PAGE, Counters::default());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let mut bindings = Vec::new();
    let mut keys = Vec::new();
    for i in 0..SETS {
        let addr = ((8 + i * 40) * PAGE) as u32;
        mem.bytes[addr as usize..addr as usize + LEN].fill(3);
        let binding = TextureBinding {
            unit: 0,
            addr,
            words: [0x1111_2222, 0x3333_4444, 0, 0],
            from_precomputed: false,
        };
        let key = fold_set_key(9, std::slice::from_ref(&binding));
        let (binding, _) = kept_set(
            &mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, LEN, key, 9,
        );
        bindings.push(binding);
        keys.push(key);
    }
    let lent = mem.lent();
    // Establishing 535 sets scene by scene burns the epoch
    // byte several times over; a real frame's sets were
    // proven together last frame, so refresh every stamp
    // to one armed epoch before the dirty writes.
    snaps.begin_scene();
    snaps.arm_scene_stamp_map(&lent, 0);
    let stamp = (snaps.scene_stamp, snaps.stamp_generation);
    for (binding, key) in bindings.iter().zip(&keys) {
        snaps.stamps.insert((binding.addr, LEN), stamp.0);
        if let Some(e) = snaps.decoded.get_mut(&(binding.addr, binding.words)) {
            e.stamp = Some(stamp);
        }
        if let Some(deps) = snaps
            .snapshot_sets
            .get_mut(key)
            .and_then(|e| e.deps.as_mut())
        {
            deps[0].stamp = Some(stamp);
        }
        mem.guest_store(binding.addr as usize, 3);
    }
    let snaps = Arc::new(Mutex::new(snaps));
    let stats = StampStats::default();
    let started = std::time::Instant::now();
    for scene in 0..SCENES {
        if scene > 0 {
            for binding in &bindings {
                mem.guest_store(binding.addr as usize, 3);
            }
        }
        snaps.lock().unwrap().begin_scene();
        let tex: Vec<_> = bindings.iter().map(|b| deferred_tex(b, true)).collect();
        let mut job = StampJob::for_test(scene as u64 + 1, tex);
        prove_stamp_job(
            &snaps,
            &lent.handle(0),
            Some((&mut mem, 0)),
            &mut job,
            &stats,
        );
        for out in &job.out {
            assert!(matches!(
                out.as_ref().map(|t| &t.frag),
                Some(TexSet::Hit(_))
            ));
        }
    }
    let s = stats.snapshot();
    eprintln!(
        "compare record 535 bench (local synthetic): {SCENES} scenes of {SETS} dirty-identical 128KiB ranges in {:?}, stamp hits {}, compare hits {}, recorded {}, compare bytes {}, arm spans {}, arm pages {}",
        started.elapsed(),
        s.hits,
        s.compare_hits,
        s.compare_recorded,
        s.compare_bytes,
        s.compare_arm_spans,
        s.compare_arm_pages
    );
    assert_eq!(s.compare_hits, (SETS * SCENES) as u64, "one compare per range a scene");
    assert_eq!(s.compare_recorded, (SETS * SCENES) as u64);
    assert_eq!(s.compare_record_skipped, 0);
    assert_eq!(s.hits, 0);
    assert_eq!(s.compare_bytes, (SETS * SCENES * PAGE) as u64);
    assert_eq!(s.compare_ranges, (SETS * SCENES) as u64);
    assert_eq!(s.compare_arm_spans, (SETS * SCENES) as u64);
    assert_eq!(
        s.compare_arm_pages, (SETS * SCENES) as u64,
        "one dirty page armed a range, not its thirty-two"
    );
}

/// Miss settle bench, ignored: sixteen scenes of forty draws
/// whose stamp proofs all miss, settled by the guest ladder.
/// Run with `--ignored --nocapture` for old-vs-new timings.
#[test]
#[ignore]
fn settle_miss_bench() {
    let _guard = attach_stamp_prover();
    let binding = stamp_binding();
    let mut total = std::time::Duration::ZERO;
    for _ in 0..20 {
        let mut mem = stamped_mem_with_geometry();
        let mut st = miss_scene_state(&binding, 16, 40);
        let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
        let started = std::time::Instant::now();
        {
            let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
            st.resolve_deferred_geometry(&ctx);
        }
        total += started.elapsed();
    }
    eprintln!("settle miss bench: 20 settles of 16x40 draws in {total:?}");
}

/// A panicking proof posts its job back tex-failed instead of
/// hanging the settle: the guest thread proves that scene
/// inline, geometry still lands, and the worker lives to take
/// the next job and to stop.
#[test]
fn stamp_worker_panic_posts_tex_failed_and_settle_recovers() {
    let _guard = attach_stamp_prover();
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (mut st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    lent.panic_on_scan.store(true, Ordering::SeqCst);
    let handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let worker = std::thread::spawn(move || run_stamp_prover(handles, lent.handle(0), None));
    end_scene_with_deferred_draw(&mut st, &binding);
    // The worker must pick the job before the settle: a job
    // still queued is one the settle helps with itself, over
    // a lent map that does not panic, and the failure this
    // test names never happens. Picked is proving, and a
    // proving job is not stealable.
    for _ in 0..10_000 {
        if st.async_resolve.slot.lock().unwrap().stamp_queue.is_empty() {
            break;
        }
        std::thread::yield_now();
    }
    assert!(
        st.async_resolve.slot.lock().unwrap().stamp_queue.is_empty(),
        "worker picked the job"
    );
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        st.resolve_deferred_geometry(&ctx);
    }
    let scene = &st.capture.scenes[0];
    assert!(Arc::ptr_eq(&scene.draws[0].textures, &list), "inline ladder recovered the set");
    assert_eq!(scene.draws[0].vertices.len(), 12, "geometry still read");
    assert_eq!(st.async_resolve.stamp_stats().failed, 1);
    st.async_resolve.stop();
    worker.join().expect("worker survives the panic and stops");
}

/// Lock order, observed: while the worker is inside a proof
/// (holding the snapshot lock), the hand-off slot is free -
/// it was released before the snapshot lock was taken - so a
/// guest thread holding guest memory and the host lock can
/// queue and settle without the worker ever waiting on either.
#[test]
fn stamp_worker_releases_slot_before_snapshot_lock() {
    let binding = stamp_binding();
    let mut mem = stamped_mem_with_geometry();
    let (st, _) = state_with_kept_set(&mut mem, &binding);
    let mut lent = mem.lent();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    lent.block_on_scan = Some(Arc::new(Mutex::new(Some((entered_tx, release_rx)))));
    let handles = ResolverHandles {
        post: st.async_resolve.clone(),
        snaps: st.texture_snapshots.clone(),
    };
    let worker = std::thread::spawn(move || run_stamp_prover(handles, lent.handle(0), None));
    {
        let mut slot = st.async_resolve.slot.lock().unwrap();
        slot.stamp_in_flight += 1;
        slot.stamp_queue.push_back(StampJob::for_test(
            1,
            vec![Some(Box::new(DeferredTextures {
                span: Some(sampler_span(&binding)),
                fheader: 9,
                want: 0,
                albedo: None,
                vert: None,
            }))],
        ));
        st.async_resolve.cv.notify_all();
    }
    entered_rx.recv().expect("worker entered the proof");
    assert!(
        st.async_resolve.slot.try_lock().is_ok(),
        "slot released before the snapshot lock"
    );
    assert!(
        st.texture_snapshots.try_lock().is_err(),
        "worker holds the snapshot lock inside the proof"
    );
    release_tx.send(()).unwrap();
    st.async_resolve.wait_idle();
    assert_eq!(st.async_resolve.stamp_stats().hits, 1);
    st.async_resolve.stop();
    worker.join().expect("stamp worker stops");
}

/// The fallback SA bank a draw reads when no default uniform
/// buffer is bound: an unchanged bank hands back the SAME
/// allocation draw after draw (no fresh copy per draw, and
/// the identity downstream arena dedup keys on), a guest
/// rewrite is seen at once, and an identical rewrite keeps
/// the identity.
#[test]
fn sa_bank_snapshot_reuses_identity_until_the_guest_rewrites_it() {
    let mut mem = StampedMemory::new(64 * PAGE, Counters::default());
    let mut st = VitaState::new(0, (64 * PAGE) as u32, Box::new(DeterministicWorld::default()));
    st.set_alloc_base((16 * PAGE) as u32);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let bank = {
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        let words: Vec<u8> = [1.0f32, 0.5, 0.25, 1.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        st.set_uniforms(&mut ctx, 0, &words, 4);
        st.sa_bank()
    };
    assert_ne!(bank, 0);
    let (first, second) = {
        let ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        (st.sa_bank_bytes(&ctx), st.sa_bank_bytes(&ctx))
    };
    assert_eq!(first.len(), 16);
    assert!(
        Arc::ptr_eq(&first, &second),
        "unchanged SA bank re-copied per draw"
    );
    // A guest store into the bank (the inlined
    // sceGxmSetUniformDataF form) stamps its page: the next
    // snapshot must carry the new byte, not the held one.
    mem.guest_store(bank as usize + 4, 0xff);
    let third = {
        let ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        st.sa_bank_bytes(&ctx)
    };
    assert_eq!(third[0], 0xff, "guest rewrite not seen");
    assert_ne!(first[0], 0xff, "held snapshot mutated");
    // Rewriting the identical byte stamps the page again;
    // the compare proof keeps the identity.
    mem.guest_store(bank as usize + 4, 0xff);
    let fourth = {
        let ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        st.sa_bank_bytes(&ctx)
    };
    assert!(
        Arc::ptr_eq(&third, &fourth),
        "identical rewrite lost the bank identity"
    );
}

/// A kept set whose snapshot entry was EVICTED still proves
/// from stamps: the dep holds the buffer, and a clean scan
/// proves guest memory still holds those bytes, so residency
/// adds nothing. Before this, eviction turned every such set
/// into a stamp miss and the guest ladder re-read and hashed
/// the whole texture to rediscover it unchanged. A resident
/// entry holding a DIFFERENT buffer still declines, and a
/// guest store after eviction still declines.
#[test]
fn an_evicted_snapshot_still_proves_its_kept_set_from_stamps() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    let len = 2 * PAGE;
    mem.bytes[addr as usize..addr as usize + len].fill(3);
    let (binding, list) =
        kept_set(&mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, len, 42, 9);
    let lent = mem.lent();
    // Evict the snapshot entry; the set (proven this scene)
    // survives the memo sweep and keeps holding the buffer.
    snaps.begin_frame();
    snaps.begin_frame();
    snaps.evict_textures_to_budget(200 << 20);
    assert!(!snaps.entries.contains_key(&(addr, len)), "entry evicted");
    assert!(snaps.snapshot_sets.contains_key(&42), "set kept");
    snaps.begin_scene();
    let got = snaps
        .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
        .expect("clean stamps prove the set past snapshot eviction");
    assert!(Arc::ptr_eq(&got, &list));
    // A guest store after eviction: the scan sees it and declines.
    mem.guest_store(addr as usize, 9);
    snaps.begin_scene();
    assert!(
        snaps
            .set_validated_stamp_only(&lent, 0, 42, 9, std::slice::from_ref(&binding))
            .is_none(),
        "a stored-into texture must not prove past eviction"
    );
}

/// An evicted snapshot re-read unchanged restores its identity
/// from the stamp recorded at eviction, without hashing the
/// returning bytes: the clean scan is the same proof the hash
/// was re-establishing. Changed contents after eviction fall
/// back to the hash and mint, exactly as before.
#[test]
fn an_evicted_snapshot_restores_identity_from_its_stamp_without_hashing() {
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    let len = 2 * PAGE;
    mem.bytes[addr as usize..addr as usize + len].fill(3);
    let first_id = {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        let pixels = snaps.get_or_read(&ctx, addr, len);
        assert_eq!(pixels[0], 3);
        snaps.pixels_id(addr, len)
    };
    assert_ne!(first_id, 0);
    assert_eq!(snaps.identity_counts.hashed_bytes, 0, "first read hashes nothing");
    // Eviction records the departing identity; a first read was
    // never hashed, so departure pays that hash once.
    snaps.begin_frame();
    snaps.begin_frame();
    snaps.evict_textures_to_budget(200 << 20);
    assert!(!snaps.entries.contains_key(&(addr, len)), "entry evicted");
    assert_eq!(snaps.identity_counts.hashed_bytes, len as u64);
    // Re-read unchanged: restored by stamp, no arrival hash.
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        let pixels = snaps.get_or_read(&ctx, addr, len);
        assert_eq!(pixels[0], 3);
    }
    assert_eq!(snaps.pixels_id(addr, len), first_id, "identity restored");
    assert_eq!(snaps.identity_counts.snapshot_restored, 1);
    assert_eq!(
        snaps.identity_counts.hashed_bytes,
        len as u64,
        "the return hashed nothing"
    );
    // Evict again (stored hash: departure hashes nothing), then
    // the guest writes: the stamp no longer proves the return,
    // so the arrival hashes and mints a history miss.
    snaps.begin_frame();
    snaps.begin_frame();
    snaps.evict_textures_to_budget(200 << 20);
    assert_eq!(snaps.identity_counts.hashed_bytes, len as u64);
    mem.guest_store(addr as usize, 9);
    {
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        let pixels = snaps.get_or_read(&ctx, addr, len);
        assert_eq!(pixels[0], 9);
    }
    assert_ne!(snaps.pixels_id(addr, len), first_id, "changed contents mint");
    assert_eq!(snaps.identity_counts.minted_history_miss, 1);
    assert_eq!(snaps.identity_counts.hashed_bytes, 2 * len as u64);
}

/// Guest memory as a page table leaves it: a store to a
/// protected page traps, stamps the page at the current epoch
/// and remaps it; a store to any other page lands direct and
/// stamps nothing. It cannot lend its bytes, so every snapshot
/// establishment reads through `read` - where a queued guest
/// store fires on its own thread, after the copy, which is
/// the interleaving a second guest core produces when it
/// stores while the host is establishing a snapshot.
struct RacingMemory {
    shared: Arc<RacingShared>,
}

struct RacingShared {
    bytes: Mutex<Vec<u8>>,
    map: Vec<AtomicU8>,
    protected: Vec<AtomicBool>,
    stack: Vec<AtomicBool>,
    epoch: AtomicU8,
    race: Mutex<Option<(Option<usize>, usize, u8)>>,
    race_write: Mutex<Option<(usize, u8)>>,
    /// Stamp-landing accounting, as a lendable map reports it:
    /// a test holds a stamper in flight across an establishment
    /// by setting `in_flight` before it.
    activity: Mutex<StampActivity>,
}

impl RacingShared {
    /// One guest store, page-table rules.
    fn guest_store(&self, off: usize, value: u8) {
        if self.protected[off >> 12].swap(false, Ordering::SeqCst) {
            self.map[off >> 12].store(self.epoch.load(Ordering::SeqCst), Ordering::SeqCst);
        }
        self.bytes.lock().unwrap()[off] = value;
    }
}

impl RacingMemory {
    fn new(len: usize) -> Self {
        let pages = len.div_ceil(PAGE) + 1;
        RacingMemory {
            shared: Arc::new(RacingShared {
                bytes: Mutex::new(vec![0u8; len]),
                map: (0..pages).map(|_| AtomicU8::new(0)).collect(),
                protected: (0..pages).map(|_| AtomicBool::new(false)).collect(),
                stack: (0..pages).map(|_| AtomicBool::new(false)).collect(),
                epoch: AtomicU8::new(1),
                race: Mutex::new(None),
                race_write: Mutex::new(None),
                activity: Mutex::new(StampActivity::default()),
            }),
        }
    }

    fn poke(&self, off: usize, bytes: &[u8]) {
        self.shared.bytes.lock().unwrap()[off..off + bytes.len()].copy_from_slice(bytes);
    }

    /// Fire this guest store inside the next snapshot read.
    fn race_store(&self, off: usize, value: u8) {
        *self.shared.race.lock().unwrap() = Some((None, off, value));
    }

    /// Fire this guest store inside the next read starting at
    /// `trigger`, for an establishment that reads several
    /// ranges and only the last one's race is the filing race.
    fn race_store_on_read(&self, trigger: usize, off: usize, value: u8) {
        *self.shared.race.lock().unwrap() = Some((Some(trigger), off, value));
    }

    /// Fire this guest store inside the next host write.
    fn race_store_on_write(&self, off: usize, value: u8) {
        *self.shared.race_write.lock().unwrap() = Some((off, value));
    }

    fn fire_write_race(&self) {
        let fire = self.shared.race_write.lock().unwrap().take();
        if let Some((at, value)) = fire {
            let shared = self.shared.clone();
            std::thread::spawn(move || shared.guest_store(at, value))
                .join()
                .expect("guest writer thread");
        }
    }
}

impl GuestMemory for RacingMemory {
    fn len(&self) -> usize {
        self.shared.bytes.lock().unwrap().len()
    }
    fn note_stack_range(&self, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        let last = ((off + len - 1) >> 12).min(self.shared.stack.len() - 1);
        for f in &self.shared.stack[(off >> 12).min(last)..=last] {
            f.store(true, Ordering::SeqCst);
        }
    }
    fn read(&self, off: usize, buf: &mut [u8]) {
        buf.copy_from_slice(&self.shared.bytes.lock().unwrap()[off..off + buf.len()]);
        let fire = {
            let mut race = self.shared.race.lock().unwrap();
            match *race {
                Some((trigger, at, value)) if trigger.is_none_or(|t| t == off) => {
                    *race = None;
                    Some((at, value))
                }
                _ => None,
            }
        };
        if let Some((at, value)) = fire {
            let shared = self.shared.clone();
            std::thread::spawn(move || shared.guest_store(at, value))
                .join()
                .expect("guest writer thread");
        }
    }
    fn write(&mut self, off: usize, bytes: &[u8]) {
        self.shared.bytes.lock().unwrap()[off..off + bytes.len()].copy_from_slice(bytes);
        self.shared.map[off >> 12].store(
            self.shared.epoch.load(Ordering::SeqCst),
            Ordering::SeqCst,
        );
        self.fire_write_race();
    }
    fn stamp_authored_range(&self, off: usize, len: usize) {
        // The engine's shape: a range touching an armed page
        // stamps whole at the current epoch, before the bump.
        if len == 0 {
            return;
        }
        let last = ((off + len - 1) >> 12).min(self.shared.map.len() - 1);
        let pages = (off >> 12).min(last)..=last;
        if pages
            .clone()
            .any(|p| self.shared.protected[p].load(Ordering::SeqCst))
        {
            let epoch = self.shared.epoch.load(Ordering::SeqCst);
            for p in pages {
                self.shared.map[p].store(epoch, Ordering::SeqCst);
            }
        }
    }
    fn write_authored(&mut self, off: usize, bytes: &[u8]) {
        // Stamped, armed and recorded by the caller; no stamp here.
        self.shared.bytes.lock().unwrap()[off..off + bytes.len()].copy_from_slice(bytes);
        self.fire_write_race();
    }
    fn dirty_since(&self, off: usize, len: usize, stamp: u8) -> Option<bool> {
        if len == 0 {
            return Some(false);
        }
        let first = (off >> 12).saturating_sub(1);
        let last = ((off + len - 1) >> 12).min(self.shared.map.len() - 1).max(first);
        Some(
            self.shared.map[first..=last]
                .iter()
                .zip(&self.shared.stack[first..=last])
                .any(|(s, stack)| {
                    stack.load(Ordering::SeqCst) || s.load(Ordering::SeqCst) >= stamp
                }),
        )
    }
    fn dirty_runs_since(
        &self,
        off: usize,
        len: usize,
        stamp: u8,
        out: &mut Vec<(usize, usize)>,
    ) -> Option<()> {
        if len == 0 {
            return Some(());
        }
        let first = off >> 12;
        let last = (off + len - 1) >> 12;
        if last >= self.shared.map.len() {
            return None;
        }
        for page in first..=last {
            let dirty = self.shared.stack[page].load(Ordering::SeqCst)
                || self.shared.map[page].load(Ordering::SeqCst) >= stamp
                || (page == first
                    && first > 0
                    && self.shared.map[first - 1].load(Ordering::SeqCst) >= stamp);
            if dirty {
                let start = (page << 12).max(off) - off;
                let end = ((page << 12) + PAGE).min(off + len) - off;
                match out.last_mut() {
                    Some((_, e)) if *e == start => *e = end,
                    _ => out.push((start, end)),
                }
            }
        }
        Some(())
    }
    fn protect_range(&self, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        let last = ((off + len - 1) >> 12).min(self.shared.protected.len() - 1);
        for f in &self.shared.protected[(off >> 12).min(last)..=last] {
            f.store(true, Ordering::SeqCst);
        }
    }
    fn dirty_epoch(&self) -> Option<u8> {
        Some(self.shared.epoch.load(Ordering::SeqCst))
    }
    fn bump_dirty_epoch(&self) -> Option<(u8, bool)> {
        let next = self.shared.epoch.load(Ordering::SeqCst).wrapping_add(1);
        if next == 0 || next == u8::MAX {
            for s in &self.shared.map {
                s.store(0, Ordering::SeqCst);
            }
            self.shared.epoch.store(1, Ordering::SeqCst);
            return Some((1, true));
        }
        self.shared.epoch.store(next, Ordering::SeqCst);
        Some((next, false))
    }
    fn stamp_activity_range(&self, _off: usize, _len: usize) -> StampActivity {
        *self.shared.activity.lock().unwrap()
    }
    fn rebase_dirty_epoch(&self, floor: u8) -> Option<u8> {
        for s in &self.shared.map {
            let v = s.load(Ordering::SeqCst);
            s.store(
                if v >= floor { v - floor + 1 } else { 0 },
                Ordering::SeqCst,
            );
        }
        let cur = self.shared.epoch.load(Ordering::SeqCst);
        let next = if cur >= floor { cur - floor + 1 } else { 1 };
        self.shared.epoch.store(next, Ordering::SeqCst);
        Some(next)
    }
}

fn ctx_racing<'a>(
    regs: &'a mut [u32; REG_COUNT],
    vfp: &'a mut [u32; VFP_ARG_COUNT],
    mem: &'a mut RacingMemory,
) -> GuestCtx<'a> {
    GuestCtx::new(regs, vfp, mem, 0)
}

/// A guest store landing while a texture snapshot is being
/// established must not be lost: armed before the read, it
/// stamps its page and the next scene re-reads; armed only
/// after the read, it lands direct on an unprotected page,
/// stamps nothing, and every later proof calls the stale
/// bytes clean.
#[test]
fn a_store_racing_texture_establishment_is_never_lost() {
    let mut mem = RacingMemory::new(64 * PAGE);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    mem.race_store(8 * PAGE + 7, 0xAB);
    let first = {
        let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        snaps.get_or_read(&ctx, addr, 2048)
    };
    assert_eq!(first[7], 0, "the read raced the store and may miss it");
    let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
    snaps.begin_scene();
    let again = snaps.get_or_read(&ctx, addr, 2048);
    assert_eq!(again[7], 0xAB, "the racing store must reach the next scene");
}

/// The vertex snapshot's form of the same race.
#[test]
fn a_store_racing_vertex_establishment_is_never_lost() {
    let mut mem = RacingMemory::new(64 * PAGE);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 12 * PAGE as u32;
    mem.race_store(12 * PAGE + 7, 0xCD);
    let first = {
        let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        snaps.get_or_read_vertices(&ctx, addr, 4096)
    };
    assert_eq!(first[7], 0, "the read raced the store and may miss it");
    let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
    snaps.begin_scene();
    let again = snaps.get_or_read_vertices(&ctx, addr, 4096);
    assert_eq!(again[7], 0xCD, "the racing store must reach the next scene");
}

/// The index snapshot's form: the racing store rewrites an
/// index, so the window the next scene derives must move.
#[test]
fn a_store_racing_index_establishment_is_never_lost() {
    let mut mem = RacingMemory::new(64 * PAGE);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 10 * PAGE as u32;
    for (i, w) in [0u16, 1, 2, 3].iter().enumerate() {
        mem.poke(10 * PAGE + i * 2, &w.to_le_bytes());
    }
    mem.race_store(10 * PAGE + 2, 5);
    let first = {
        let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        snaps.get_or_read_indices(&ctx, addr, 8, 2)
    };
    assert_eq!(first.vertex_count, 4, "the read raced the store");
    let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
    snaps.begin_scene();
    let again = snaps.get_or_read_indices(&ctx, addr, 8, 2);
    assert_eq!(again.vertex_count, 6, "the racing index must widen the window");
}

/// The uniform window snapshot's form of the same race.
#[test]
fn a_store_racing_window_establishment_is_never_lost() {
    let mut mem = RacingMemory::new(64 * PAGE);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 14 * PAGE as u32;
    mem.race_store(14 * PAGE + 3, 0xEF);
    let first = {
        let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        snaps.get_or_read_window(&ctx, addr, 64)
    };
    assert_eq!(first[3], 0, "the read raced the store and may miss it");
    let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
    snaps.begin_scene();
    let again = snaps.get_or_read_window(&ctx, addr, 64);
    assert_eq!(again[3], 0xEF, "the racing store must reach the next scene");
}

/// The gather memo files on the second sighting; a store
/// racing that gather must unfile it, not be filed over.
#[test]
fn a_store_racing_gather_filing_is_never_lost() {
    let mut mem = RacingMemory::new(64 * PAGE);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let (a0, a1) = (12 * PAGE as u32, 13 * PAGE as u32);
    for v in 0..64usize {
        mem.poke(12 * PAGE + v * 4, &[0x10 + v as u8, 0x11, 0x12, 0x13]);
        mem.poke(13 * PAGE + v * 2, &[0xa0 + v as u8, 0xa1]);
    }
    let streams = [
        VertexStreamInfo {
            stride: 4,
            column: 4,
            per_instance: false,
        },
        VertexStreamInfo {
            stride: 2,
            column: 2,
            per_instance: false,
        },
    ];
    let base = [0u32, 4];
    let idx = DrawIndices {
        bytes: Arc::from(&[][..]),
        first_vertex: 0,
        vertex_count: 64,
        gather: None,
    };
    let mut read = |snaps: &mut TextureSnapshots, mem: &mut RacingMemory| {
        snaps.begin_scene();
        let ctx = ctx_racing(&mut regs, &mut vfp, mem);
        let v = snaps.read_draw_vertices(
            &ctx,
            &idx,
            false,
            &streams,
            &[a0, a1],
            &base,
            &RowLayout::columns(&streams, &base),
            6,
        );
        snaps.end_scene_for_test();
        v
    };
    let first = read(&mut snaps, &mut mem);
    mem.race_store(13 * PAGE + 10, 0xEE);
    let second = read(&mut snaps, &mut mem);
    assert!(Arc::ptr_eq(&first, &second), "the filing gather raced the store");
    let third = read(&mut snaps, &mut mem);
    assert_eq!(
        third[5 * 6 + 4],
        0xEE,
        "the racing store must unfile the memo"
    );
}

/// The instanced memo's form: a store racing the filing
/// expansion must unfile it.
#[test]
fn a_store_racing_instanced_filing_is_never_lost() {
    let mut mem = RacingMemory::new(64 * PAGE);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let (ia, a0, a1) = (11 * PAGE as u32, 12 * PAGE as u32, 13 * PAGE as u32);
    for (i, w) in [0u16, 1, 2, 2, 3, 0].iter().enumerate() {
        mem.poke(11 * PAGE + i * 2, &w.to_le_bytes());
    }
    for v in 0..16usize {
        mem.poke(12 * PAGE + v * 4, &[0x10 + v as u8, 0x11, 0x12, 0x13]);
        mem.poke(13 * PAGE + v * 2, &[0xa0 + v as u8, 0xa1]);
    }
    let streams = [
        VertexStreamInfo {
            stride: 4,
            column: 4,
            per_instance: false,
        },
        VertexStreamInfo {
            stride: 2,
            column: 2,
            per_instance: true,
        },
    ];
    let base = [0u32, 4];
    let mut read = |snaps: &mut TextureSnapshots, mem: &mut RacingMemory| {
        snaps.begin_scene();
        let ctx = ctx_racing(&mut regs, &mut vfp, mem);
        let out = snaps
            .read_instanced_draw(
                &ctx,
                ia,
                36,
                2,
                6,
                &streams,
                &[a0, a1],
                &RowLayout::columns(&streams, &base),
                6,
            )
            .expect("three instances of a four-vertex quad expand");
        snaps.end_scene_for_test();
        out
    };
    let (_, v1) = read(&mut snaps, &mut mem);
    mem.race_store_on_read(13 * PAGE, 13 * PAGE + 2, 0xEE);
    let (_, v2) = read(&mut snaps, &mut mem);
    assert!(Arc::ptr_eq(&v1, &v2), "the filing expansion raced the store");
    let (_, v3) = read(&mut snaps, &mut mem);
    assert_eq!(
        v3[4 * 6 + 4],
        0xEE,
        "the racing store must unfile the memo"
    );
}

/// A guest store racing an authored picture must not be lost:
/// armed before the host write, it stamps its page and the
/// next scene re-reads; armed only after the write, it lands
/// direct on an unprotected page, stamps nothing, and every
/// later proof calls the authored bytes clean.
#[test]
fn a_store_racing_an_authored_picture_is_never_lost() {
    let mut mem = RacingMemory::new(64 * PAGE);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    let picture: Arc<[u8]> = vec![0x11u8; 2048].into();
    mem.race_store_on_write(8 * PAGE + 7, 0xAB);
    {
        let mut ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.author(&mut ctx, addr, picture.clone());
    }
    let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
    snaps.begin_scene();
    let again = snaps.get_or_read(&ctx, addr, 2048);
    assert_eq!(again[7], 0xAB, "the racing store must reach the next scene");

    // Without a racing store the authored entry proves clean:
    // the same buffer back, no re-read or compare.
    let mut mem = RacingMemory::new(64 * PAGE);
    let mut snaps = TextureSnapshots::new();
    {
        let mut ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.author(&mut ctx, addr, picture.clone());
    }
    let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
    snaps.begin_scene();
    let clean = snaps.get_or_read(&ctx, addr, 2048);
    assert!(Arc::ptr_eq(&clean, &picture), "authored picture proves clean");
}

/// An authored picture must dirty a snapshot that overlaps
/// it under a different key: a longer entry established over
/// the same bytes holds its own stamp, and the authored
/// write - which stamps nothing for its own entry - must
/// still reach that stamp, or the longer entry serves the
/// pre-picture bytes as clean for ever.
#[test]
fn an_authored_picture_dirties_an_overlapping_snapshot() {
    let mut mem = RacingMemory::new(64 * PAGE);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    mem.poke(addr as usize, &[0x22u8; PAGE]);
    let first = {
        let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        snaps.get_or_read(&ctx, addr, PAGE)
    };
    assert!(first.iter().all(|&b| b == 0x22));
    // The overlapping entry proves clean before the picture,
    // so its stamp is the only thing that can dirty it.
    {
        let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        let clean = snaps.get_or_read(&ctx, addr, PAGE);
        assert!(Arc::ptr_eq(&clean, &first), "overlap proves clean");
    }
    // A shorter picture authored inside the entry's range.
    let picture: Arc<[u8]> = vec![0x11u8; 2048].into();
    {
        let mut ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.author(&mut ctx, addr + 1024, picture);
    }
    let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
    snaps.begin_scene();
    let again = snaps.get_or_read(&ctx, addr, PAGE);
    assert!(
        again[..1024].iter().all(|&b| b == 0x22),
        "bytes before the picture keep their value"
    );
    assert!(
        again[1024..3072].iter().all(|&b| b == 0x11),
        "the overlapping entry must re-read the authored bytes"
    );
    assert!(
        again[3072..].iter().all(|&b| b == 0x22),
        "bytes after the picture keep their value"
    );
}

/// Authored-picture bench, ignored: one 960x544 NV12 surface
/// authored, then proven clean, then dirtied and compared.
/// Run with `--ignored --nocapture`.
#[test]
#[ignore]
fn authored_picture_bench() {
    let len = 960 * 544 * 3 / 2;
    let addr = 8 * PAGE as u32;
    let picture: Arc<[u8]> = vec![0x11u8; len].into();
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut mem = RacingMemory::new(addr as usize + len + PAGE);
    let mut snaps = TextureSnapshots::new();
    let rounds = 200;
    let started = std::time::Instant::now();
    for _ in 0..rounds {
        let mut ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.author(&mut ctx, addr, picture.clone());
    }
    let author = started.elapsed();
    let started = std::time::Instant::now();
    for _ in 0..rounds {
        let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        std::hint::black_box(snaps.get_or_read(&ctx, addr, len));
    }
    let clean = started.elapsed();
    let started = std::time::Instant::now();
    for _ in 0..rounds {
        mem.shared.guest_store(addr as usize + 7, 0x11);
        let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        std::hint::black_box(snaps.get_or_read(&ctx, addr, len));
    }
    let dirty = started.elapsed();
    eprintln!(
        "authored bench {rounds} rounds of {len} bytes: author {author:?}, clean proof {clean:?}, dirty compare {dirty:?}"
    );
}

/// Changed-verdict bench, ignored: one 2 MiB texture the
/// guest rewrote, differing only at the last byte, re-read
/// with and without the compare's changed verdict noted.
/// Without it the guest thread compares the dirty bytes a
/// second time before the copy it owes either way; with it
/// only the copy remains. Synthetic and local - it prices
/// the removed memcmp, not a phone frame. Run with
/// `--ignored --nocapture`, release for the numbers.
#[test]
#[ignore]
fn compare_changed_bench() {
    let len = 2 * 1024 * 1024;
    let rounds = 60;
    for (name, dirty_every) in [("whole-dirty", 1usize), ("half-dirty", 2usize)] {
        for noted in [false, true] {
            let c = Counters::default();
            let mut mem = StampedMemory::new(len + PAGE, c);
            for (i, b) in mem.bytes.iter_mut().enumerate() {
                *b = (i % 251) as u8;
            }
            let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
            let mut snaps = TextureSnapshots::new();
            {
                let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
                std::hint::black_box(snaps.get_or_read(&ctx, 0, len));
            }
            let mut total = std::time::Duration::ZERO;
            for round in 0..rounds {
                snaps.begin_scene();
                snaps.end_scene_for_test();
                for page in (0..len / PAGE).step_by(dirty_every) {
                    let same = mem.bytes[page * PAGE];
                    mem.guest_store(page * PAGE, same);
                }
                mem.guest_store(len - 1, round as u8);
                if noted {
                    snaps.note_compare_changed(&[ChangedRange::bare((0, len))]);
                }
                let started = std::time::Instant::now();
                let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
                std::hint::black_box(snaps.get_or_read(&ctx, 0, len));
                total += started.elapsed();
            }
            eprintln!(
                "compare-changed bench {name} noted={noted}: {rounds} rounds of {len} bytes in {total:?} ({:.1} us/round)",
                total.as_micros() as f64 / rounds as f64
            );
        }
    }
}

/// A peer core storing into a texture between two draws of
/// ONE scene: the scene-scoped shortcut must not serve the
/// pre-store bytes while parallel resumes are live.
#[test]
fn a_peer_store_mid_scene_is_seen_while_parallel_resumes_are_live() {
    let mut mem = RacingMemory::new(64 * PAGE);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    snaps.set_parallel_resumes_live(true);
    let first = {
        let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        snaps.get_or_read(&ctx, addr, 2048)
    };
    assert_eq!(first[7], 0);
    // A repeat draw in the same scene: this is the one that
    // records the texture checked for the scene.
    let repeat = {
        let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read(&ctx, addr, 2048)
    };
    assert_eq!(repeat[7], 0);
    // The peer's store, same scene, after the repeat draw
    // checked the texture.
    mem.shared.guest_store(8 * PAGE + 7, 0xAB);
    let second = {
        let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.get_or_read(&ctx, addr, 2048)
    };
    assert_eq!(
        second[7], 0xAB,
        "a same-scene repeat under parallel resumes re-proves from stamps"
    );
    snaps.set_parallel_resumes_live(false);
}

/// A stamper that loaded the epoch BEFORE the scene armed its
/// stamp and lands after the establishment read: it stamps
/// the old epoch under the recorded scene stamp, so the page
/// reads clean over the new bytes for ever - unless the
/// establishment validates the landing accounting across its
/// read and records no stamp while a landing overlaps it.
#[test]
fn an_establishment_overlapping_a_stamp_landing_records_no_stamp() {
    let mut mem = RacingMemory::new(64 * PAGE);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let addr = 8 * PAGE as u32;
    // The peer's stamper is in flight, holding the pre-scene
    // epoch, while the snapshot is established.
    mem.shared.activity.lock().unwrap().in_flight = 1;
    let first = {
        let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
        snaps.begin_scene();
        snaps.get_or_read(&ctx, addr, 2048)
    };
    assert_eq!(first[7], 0, "the read may miss the in-flight store");
    // The landing completes: bytes land, stamped at the epoch
    // it loaded before the scene bump - below the scene stamp.
    {
        let mut activity = mem.shared.activity.lock().unwrap();
        activity.in_flight = 0;
        activity.completed += 1;
    }
    mem.shared.map[8].store(1, Ordering::SeqCst);
    mem.shared.bytes.lock().unwrap()[8 * PAGE + 7] = 0xAB;
    // Next scene must see the store, not prove the stale
    // bytes clean from a stamp recorded over the landing.
    let ctx = ctx_racing(&mut regs, &mut vfp, &mut mem);
    snaps.begin_scene();
    let second = snaps.get_or_read(&ctx, addr, 2048);
    assert_eq!(
        second[7], 0xAB,
        "no stamp may be recorded over an overlapping landing"
    );
}

/// The gather memo's landing form: a stamper in flight across
/// the filing gather stamps below the scene stamp when it
/// lands, so filing over it proves stale rows clean for ever.
#[test]
fn a_landing_overlapping_gather_filing_records_no_memo() {
    let mut mem = RacingMemory::new(64 * PAGE);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let (a0, a1) = (12 * PAGE as u32, 13 * PAGE as u32);
    for v in 0..64usize {
        mem.poke(12 * PAGE + v * 4, &[0x10 + v as u8, 0x11, 0x12, 0x13]);
        mem.poke(13 * PAGE + v * 2, &[0xa0 + v as u8, 0xa1]);
    }
    let streams = [
        VertexStreamInfo { stride: 4, column: 4, per_instance: false },
        VertexStreamInfo { stride: 2, column: 2, per_instance: false },
    ];
    let base = [0u32, 4];
    let idx = DrawIndices {
        bytes: Arc::from(&[][..]),
        first_vertex: 0,
        vertex_count: 64,
        gather: None,
    };
    let mut read = |snaps: &mut TextureSnapshots, mem: &mut RacingMemory| {
        snaps.begin_scene();
        let ctx = ctx_racing(&mut regs, &mut vfp, mem);
        let v = snaps.read_draw_vertices(
            &ctx, &idx, false, &streams, &[a0, a1], &base,
            &RowLayout::columns(&streams, &base), 6,
        );
        snaps.end_scene_for_test();
        v
    };
    let _first = read(&mut snaps, &mut mem);
    mem.shared.activity.lock().unwrap().in_flight = 1;
    let _second = read(&mut snaps, &mut mem);
    {
        let mut activity = mem.shared.activity.lock().unwrap();
        activity.in_flight = 0;
        activity.completed += 1;
    }
    mem.shared.map[13].store(1, Ordering::SeqCst);
    mem.shared.bytes.lock().unwrap()[13 * PAGE + 10] = 0xEE;
    let third = read(&mut snaps, &mut mem);
    assert_eq!(
        third[5 * 6 + 4], 0xEE,
        "no gather memo may be filed over an overlapping landing"
    );
}

/// The instanced memo's landing form, same contract.
#[test]
fn a_landing_overlapping_instanced_filing_records_no_memo() {
    let mut mem = RacingMemory::new(64 * PAGE);
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let (ia, a0, a1) = (11 * PAGE as u32, 12 * PAGE as u32, 13 * PAGE as u32);
    for (i, w) in [0u16, 1, 2, 2, 3, 0].iter().enumerate() {
        mem.poke(11 * PAGE + i * 2, &w.to_le_bytes());
    }
    for v in 0..16usize {
        mem.poke(12 * PAGE + v * 4, &[0x10 + v as u8, 0x11, 0x12, 0x13]);
        mem.poke(13 * PAGE + v * 2, &[0xa0 + v as u8, 0xa1]);
    }
    let streams = [
        VertexStreamInfo { stride: 4, column: 4, per_instance: false },
        VertexStreamInfo { stride: 2, column: 2, per_instance: true },
    ];
    let base = [0u32, 4];
    let mut read = |snaps: &mut TextureSnapshots, mem: &mut RacingMemory| {
        snaps.begin_scene();
        let ctx = ctx_racing(&mut regs, &mut vfp, mem);
        let out = snaps
            .read_instanced_draw(
                &ctx, ia, 36, 2, 6, &streams, &[a0, a1],
                &RowLayout::columns(&streams, &base), 6,
            )
            .expect("three instances of a four-vertex quad expand");
        snaps.end_scene_for_test();
        out
    };
    let _first = read(&mut snaps, &mut mem);
    mem.shared.activity.lock().unwrap().in_flight = 1;
    let _second = read(&mut snaps, &mut mem);
    {
        let mut activity = mem.shared.activity.lock().unwrap();
        activity.in_flight = 0;
        activity.completed += 1;
    }
    mem.shared.map[13].store(1, Ordering::SeqCst);
    mem.shared.bytes.lock().unwrap()[13 * PAGE + 2] = 0xEE;
    let (_, third) = read(&mut snaps, &mut mem);
    assert_eq!(
        third[4 * 6 + 4], 0xEE,
        "no instanced memo may be filed over an overlapping landing"
    );
}

/// [`StampedMemory`] behind a backing that cannot lend its
/// bytes: every compare that reaches the whole range must
/// copy through `read` to decide, as the unlent exit names.
struct UnlentMemory(StampedMemory);

impl GuestMemory for UnlentMemory {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn read(&self, off: usize, buf: &mut [u8]) {
        self.0.read(off, buf)
    }
    fn write(&mut self, off: usize, bytes: &[u8]) {
        self.0.write(off, bytes)
    }
    fn note_stack_range(&self, off: usize, len: usize) {
        self.0.note_stack_range(off, len)
    }
    fn dirty_since(&self, off: usize, len: usize, stamp: u8) -> Option<bool> {
        self.0.dirty_since(off, len, stamp)
    }
    fn dirty_runs_since(
        &self,
        off: usize,
        len: usize,
        stamp: u8,
        out: &mut Vec<(usize, usize)>,
    ) -> Option<()> {
        self.0.dirty_runs_since(off, len, stamp, out)
    }
    fn bump_dirty_epoch(&self) -> Option<(u8, bool)> {
        self.0.bump_dirty_epoch()
    }
    fn dirty_epoch(&self) -> Option<u8> {
        self.0.dirty_epoch()
    }
    fn rebase_dirty_epoch(&self, floor: u8) -> Option<u8> {
        self.0.rebase_dirty_epoch(floor)
    }
    fn protect_range(&self, off: usize, len: usize) {
        self.0.protect_range(off, len)
    }
    fn stamp_activity_range(&self, off: usize, len: usize) -> StampActivity {
        self.0.stamp_activity_range(off, len)
    }
}

/// AN UNLENT UNCHANGED SNAPSHOT COMPARES WITHOUT A WHOLE COPY.
///
/// The unlent exit copied the whole range into a fresh
/// allocation - zeroed, copied, compared, discarded - only
/// to hand the retained buffer back, 2.79 GB of it
/// cumulative on the phone log. Two shapes reach it: a
/// range running past the region end, whose retained
/// buffer is the clamped prefix the backing CAN lend in
/// place, and a backing that cannot lend at all, where the
/// compare can read through a reused scratch in chunks and
/// stop at the first difference instead of materialising
/// the range to learn it changed in its first bytes. The
/// arm before the compare is unchanged either way: one
/// whole-range protect a repeat, as the establishment
/// owes under parallel resumes.
#[test]
fn an_unlent_unchanged_snapshot_compares_without_a_whole_copy() {
    // Overhang: 4 pages resident of an 8-page range.
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let (addr, len) = (60 * PAGE as u32, 8 * PAGE);
    mem.bytes[addr as usize..].fill(3);
    let first = {
        snaps.begin_scene();
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        let pixels = snaps.get_or_read(&ctx, addr, len);
        snaps.end_scene_for_test();
        pixels
    };
    assert_eq!(first.len(), 4 * PAGE, "the retained buffer is the clamped prefix");
    for _ in 0..4 {
        mem.guest_store(addr as usize, 3);
        c.borrows.set(0);
        c.reads.set(0);
        c.bytes_read.set(0);
        c.protects.set(0);
        snaps.begin_scene();
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        let pixels = snaps.get_or_read(&ctx, addr, len);
        snaps.end_scene_for_test();
        assert!(Arc::ptr_eq(&pixels, &first), "unchanged keeps its buffer");
        assert_eq!(
            (c.reads.get(), c.bytes_read.get()),
            (0, 0),
            "no byte is copied out to decide an overhang range unchanged"
        );
        assert_eq!(
            c.borrows.get(),
            3,
            "whole borrow refused, prefix borrowed, prefix-plus-one refused"
        );
        assert_eq!(c.protects.get(), 1, "the whole range still arms before the compare");
    }
    // A change in the resident prefix still establishes fresh bytes.
    mem.guest_store(addr as usize, 9);
    snaps.begin_scene();
    let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
    let changed = snaps.get_or_read(&ctx, addr, len);
    snaps.end_scene_for_test();
    assert_eq!(changed[0], 9);
    assert!(!Arc::ptr_eq(&changed, &first));

    // Unlent backing, 1 MiB range re-dirtied over more than
    // three quarters of its pages with identical bytes, so
    // the dirty-run re-read declines and the whole compare
    // decides.
    let c = Counters::default();
    let mut mem = UnlentMemory(StampedMemory::new(320 * PAGE, c.clone()));
    let mut snaps = TextureSnapshots::new();
    let (addr, len) = (8 * PAGE as u32, 256 * PAGE);
    mem.0.bytes[addr as usize..addr as usize + len].fill(5);
    let first = {
        snaps.begin_scene();
        let ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        let pixels = snaps.get_or_read(&ctx, addr, len);
        snaps.end_scene_for_test();
        pixels
    };
    for page in 0..224 {
        mem.0.guest_store(addr as usize + page * PAGE, 5);
    }
    c.reads.set(0);
    c.bytes_read.set(0);
    c.protects.set(0);
    snaps.begin_scene();
    let ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
    let pixels = snaps.get_or_read(&ctx, addr, len);
    snaps.end_scene_for_test();
    assert!(Arc::ptr_eq(&pixels, &first), "unchanged keeps its buffer");
    assert_eq!(
        c.bytes_read.get(),
        len as u64,
        "the compare reads the range once, through scratch"
    );
    assert_eq!(c.reads.get(), 4, "in 256 KiB chunks, not one whole copy");
    assert_eq!(c.protects.get(), 1, "the whole range still arms before the compare");
    // A difference in the first chunk stops the compare
    // there; only the establishment copy reads whole.
    for page in 0..224 {
        mem.0.guest_store(addr as usize + page * PAGE, 5);
    }
    mem.0.guest_store(addr as usize, 7);
    c.reads.set(0);
    c.bytes_read.set(0);
    let compared = snaps.insert_compared_bytes;
    snaps.begin_scene();
    let ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
    let changed = snaps.get_or_read(&ctx, addr, len);
    snaps.end_scene_for_test();
    assert_eq!(
        snaps.insert_compared_bytes - compared,
        0,
        "the chunk compare already proved the change; its insert re-scans nothing"
    );
    assert_eq!(changed[0], 7);
    assert!(!Arc::ptr_eq(&changed, &first));
    assert_eq!(
        c.bytes_read.get(),
        (64 * PAGE + len) as u64,
        "one chunk compared, then the establishment copy"
    );
}

/// Unlent bench, ignored, local synthetic: thirty-two
/// 128 KiB overhang ranges and thirty-two 128 KiB unlent
/// ranges a scene, each re-dirtied identically over most
/// of its pages so the whole compare decides. Counts
/// printed, not asserted, so the same bench runs before
/// and after the whole-copy removal; times are this
/// host's, not a phone's.
#[test]
#[ignore]
fn unlent_whole_copy_bench() {
    const SETS: usize = 32;
    const SCENES: usize = 50;
    const LEN: usize = 32 * PAGE;
    // Overhang arm: each range's last 8 pages run past the
    // region end, so 24 pages are resident.
    let c = Counters::default();
    let mut mem = StampedMemory::new((SETS * 40) * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let mut addrs = Vec::new();
    for i in 0..SETS {
        let addr = ((i * 40 + 16) * PAGE) as u32;
        mem.bytes[addr as usize..].fill(3);
        addrs.push(addr);
    }
    // One region end serves one overhang range; the rest
    // sit wholly inside and take the lent compare, so this
    // arm prices the last range's shape at SETS width by
    // re-reading it under distinct lengths past the end.
    let addr = addrs[SETS - 1];
    let lens: Vec<usize> = (0..SETS).map(|i| LEN + i * PAGE).collect();
    for &len in &lens {
        snaps.begin_scene();
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        let _ = snaps.get_or_read(&ctx, addr, len);
        snaps.end_scene_for_test();
    }
    c.borrows.set(0);
    c.reads.set(0);
    c.bytes_read.set(0);
    c.protects.set(0);
    let started = std::time::Instant::now();
    for _ in 0..SCENES {
        mem.guest_store(addr as usize, 3);
        snaps.begin_scene();
        let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
        for &len in &lens {
            let _ = snaps.get_or_read(&ctx, addr, len);
        }
        snaps.end_scene_for_test();
    }
    eprintln!(
        "unlent bench overhang (local synthetic): {SCENES} scenes of {SETS} overhang ranges, ladder {:?}, borrows {}, reads {} ({}B), protects {}",
        started.elapsed(),
        c.borrows.get(),
        c.reads.get(),
        c.bytes_read.get(),
        c.protects.get()
    );
    // Unlent arm: distinct ranges, no lending at all.
    let c = Counters::default();
    let mut mem = UnlentMemory(StampedMemory::new((16 + SETS * 40) * PAGE, c.clone()));
    let mut snaps = TextureSnapshots::new();
    let mut addrs = Vec::new();
    for i in 0..SETS {
        let addr = ((8 + i * 40) * PAGE) as u32;
        mem.0.bytes[addr as usize..addr as usize + LEN].fill(5);
        addrs.push(addr);
        snaps.begin_scene();
        let ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        let _ = snaps.get_or_read(&ctx, addr, LEN);
        snaps.end_scene_for_test();
    }
    c.reads.set(0);
    c.bytes_read.set(0);
    c.protects.set(0);
    let started = std::time::Instant::now();
    for _ in 0..SCENES {
        for &addr in &addrs {
            for page in 0..28 {
                mem.0.guest_store(addr as usize + page * PAGE, 5);
            }
        }
        snaps.begin_scene();
        let ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        for &addr in &addrs {
            let _ = snaps.get_or_read(&ctx, addr, LEN);
        }
        snaps.end_scene_for_test();
    }
    eprintln!(
        "unlent bench unlent (local synthetic): {SCENES} scenes of {SETS} unlent ranges, ladder {:?}, reads {} ({}B), protects {}",
        started.elapsed(),
        c.reads.get(),
        c.bytes_read.get(),
        c.protects.get()
    );
}

/// A COMPARE-CHANGED ESTABLISHMENT CARRIES ITS BYTES FROM
/// THE PROVER. The changed verdict used to ride the miss
/// as a bare range and the guest build then copied the
/// whole range inside the flip settle - 3.59 GB of it
/// cumulative on the phone log - although the prover had
/// just read those bytes to decide them changed. The
/// prover now copies the range whole beside its verdict
/// and the build establishes from the carried buffer,
/// borrowing nothing, where the landing accounting over
/// the range stands quiescent and unchanged from the
/// compare's own capture to the build: a guest rewriting
/// the range between the two completes a landing, the
/// carry declines, and the build copies live bytes
/// exactly as before. The whole arm before the
/// establishment stands either way, and the stamp the
/// carried establishment records proves the next scene.
#[test]
fn a_compare_changed_establishment_carries_its_bytes() {
    let binding = stamp_binding();
    let c = Counters::default();
    let mut mem = StampedMemory::new(64 * PAGE, c.clone());
    mem.bytes[8 * PAGE..10 * PAGE].fill(3);
    let (st, list) = state_with_kept_set(&mut mem, &binding);
    let lent = mem.lent();
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    // Prove one changed scene, then establish the noted
    // range as the build does and re-file the rebuilt list
    // as `finish_miss` files it, returning that list.
    let prove_and_build = |mem: &mut StampedMemory,
                           regs: &mut [u32; REG_COUNT],
                           vfp: &mut [u32; VFP_ARG_COUNT],
                           scene: u64,
                           held: &Arc<[crate::capture::BoundTexture]>,
                           rewrite: Option<u8>|
     -> Arc<[crate::capture::BoundTexture]> {
        st.texture_snapshots.lock().unwrap().begin_scene();
        let mut job = StampJob::for_test(scene, vec![deferred_tex(&binding, true)]);
        let stats = StampStats::default();
        c.borrows.set(0);
        c.protects.set(0);
        prove_stamp_job(
            &st.texture_snapshots,
            &lent.handle(0),
            Some((mem, 0)),
            &mut job,
            &stats,
        );
        assert_eq!(stats.snapshot().compare_changed, 1);
        assert_eq!(
            (c.borrows.get(), c.protects.get()),
            (2, 1),
            "the dirty page compared, the whole range copied beside the verdict, one arm span"
        );
        if let Some(value) = rewrite {
            mem.guest_store(8 * PAGE, value);
        }
        let resolved = job
            .out
            .into_iter()
            .next()
            .flatten()
            .expect("one resolved draw");
        let TexSet::Miss(_, _, changed) = resolved.frag else {
            panic!("changed bytes must miss");
        };
        let mut snaps = st.texture_snapshots.lock().unwrap();
        snaps.note_compare_changed(&changed);
        c.borrows.set(0);
        c.protects.set(0);
        let hashed = snaps.identity_counts.hashed_bytes;
        let compared = snaps.insert_compared_bytes;
        let ctx = ctx_over(regs, vfp, mem);
        let pixels = snaps.get_or_read(&ctx, binding.addr, 2 * PAGE);
        // The compare already proved these bytes differ
        // from the held buffer, so the establishment insert
        // must not re-scan old against new to the first
        // difference. A declined carry copies live bytes no
        // compare decided against the held buffer, and its
        // insert still compares whole.
        assert_eq!(
            snaps.insert_compared_bytes - compared,
            if rewrite.is_some() { 2 * PAGE as u64 } else { 0 },
            "a proven-changed establishment re-compares nothing in its insert"
        );
        // The prover hashed the carried bytes beside its
        // copy - and the departing held buffer, whose hash
        // no arrival had paid - so the build hashes nothing
        // on a carried establishment. A declined carry
        // copies live bytes the prover never hashed and
        // pays that one arrival hash here, as before.
        assert_eq!(
            snaps.identity_counts.hashed_bytes - hashed,
            if rewrite.is_some() { 2 * PAGE as u64 } else { 0 },
            "identity hashing rides the carry, not the build"
        );
        let mut tex = held[0].clone();
        tex.pixels = pixels;
        let entry = DecodedEntry {
            res: Ok(tex.clone()),
            snap: Some((binding.addr, 2 * PAGE)),
            valid_scene: snaps.scene_seq,
            stamp: snaps.proof_stamp((binding.addr, 2 * PAGE)),
            used_frame: snaps.frame_seq,
            palette: None,
        };
        snaps.decoded.insert((binding.addr, binding.words), entry);
        let key = fold_set_key(9, std::slice::from_ref(&binding));
        let live: Arc<[crate::capture::BoundTexture]> = vec![tex].into();
        snaps.set_insert(key, 9, std::slice::from_ref(&binding), live.clone());
        live
    };
    let original_id = st
        .texture_snapshots
        .lock()
        .unwrap()
        .pixels_id(binding.addr, 2 * PAGE);
    assert_ne!(original_id, 0);
    mem.guest_store(8 * PAGE, 9);
    let live = prove_and_build(&mut mem, &mut regs, &mut vfp, 1, &list, None);
    assert!(!Arc::ptr_eq(&live, &list), "the set rebuilds");
    assert!(live[0].pixels.contains(&9), "over the carried byte");
    assert_eq!(
        (c.borrows.get(), c.protects.get()),
        (0, 1),
        "the build copies nothing; the whole range still arms before it establishes"
    );
    // The stamp the carried establishment recorded proves
    // the next scene from the map alone.
    st.texture_snapshots.lock().unwrap().begin_scene();
    let mut job = StampJob::for_test(2, vec![deferred_tex(&binding, true)]);
    let stats = StampStats::default();
    prove_stamp_job(
        &st.texture_snapshots,
        &lent.handle(0),
        Some((&mut mem, 0)),
        &mut job,
        &stats,
    );
    assert!(matches!(
        job.out.first().and_then(|o| o.as_ref()).map(|t| &t.frag),
        Some(TexSet::Hit(got)) if Arc::ptr_eq(got, &live)
    ));
    let s = stats.snapshot();
    assert_eq!(
        (s.hits, s.compare_hits, s.compare_bytes),
        (1, 0, 0),
        "recorded stamp proves, no re-compare"
    );
    // A guest rewriting the range between the prover's
    // copy and the build declines the carry: the build
    // copies the live byte, never the carried one.
    mem.guest_store(8 * PAGE, 10);
    let live = prove_and_build(&mut mem, &mut regs, &mut vfp, 3, &live, Some(11));
    assert!(live[0].pixels.contains(&11), "over the live byte");
    assert!(!live[0].pixels.contains(&10), "not the carried byte");
    assert_eq!(
        (c.borrows.get(), c.protects.get()),
        (1, 1),
        "a declined carry copies whole in the build, as before"
    );
    // The original contents return: the held hash the
    // prover paid at their departure recorded them, and
    // the carried hash of their return reclaims the
    // original identity exact.
    mem.guest_store(8 * PAGE, 3);
    let live = prove_and_build(&mut mem, &mut regs, &mut vfp, 4, &live, None);
    assert!(live[0].pixels.iter().all(|&byte| byte == 3));
    assert_eq!(
        st.texture_snapshots
            .lock()
            .unwrap()
            .pixels_id(binding.addr, 2 * PAGE),
        original_id,
        "returning contents reclaim their identity by the carried hashes"
    );
}

/// Carried-establishment bench, ignored, local synthetic:
/// thirty-two sets of one 128 KiB dependency each, the
/// guest rewriting the LAST byte of every range a scene -
/// the late difference an insert re-scan pays whole - the
/// prover comparing and the establishment re-reading in
/// turn, the rebuilt list re-filed as the build files it.
/// Counts printed, not asserted, so the same bench runs
/// before and after the carry; times are this host's,
/// split prover against establishment, not a phone's.
#[test]
#[ignore]
fn compare_carried_establishment_bench() {
    const SETS: usize = 32;
    const SCENES: usize = 50;
    const LEN: usize = 32 * PAGE;
    let c = Counters::default();
    let mut mem = StampedMemory::new((16 + SETS * 40) * PAGE, c.clone());
    let (mut regs, mut vfp) = ([0u32; REG_COUNT], [0u32; VFP_ARG_COUNT]);
    let mut snaps = TextureSnapshots::new();
    let words = [0x1111_2222, 0x3333_4444, 0, 0];
    let mut bindings = Vec::new();
    for i in 0..SETS {
        let addr = ((8 + i * 40) * PAGE) as u32;
        mem.bytes[addr as usize..addr as usize + LEN].fill(3);
        let binding = TextureBinding {
            unit: 0,
            addr,
            words,
            from_precomputed: false,
        };
        let key = fold_set_key(9, std::slice::from_ref(&binding));
        kept_set(&mut mem, &mut snaps, &mut regs, &mut vfp, 0, addr, LEN, key, 9);
        bindings.push(binding);
    }
    let snaps = Arc::new(Mutex::new(snaps));
    let lent = mem.lent();
    c.borrows.set(0);
    c.protects.set(0);
    let mut prover = std::time::Duration::ZERO;
    let mut build = std::time::Duration::ZERO;
    for scene in 0..SCENES {
        for binding in &bindings {
            mem.guest_store(binding.addr as usize + LEN - 1, 9 + (scene % 2) as u8);
        }
        snaps.lock().unwrap().begin_scene();
        let tex: Vec<_> = bindings
            .iter()
            .map(|binding| deferred_tex(binding, true))
            .collect();
        let mut job = StampJob::for_test(scene as u64 + 1, tex);
        let started = std::time::Instant::now();
        prove_stamp_job(
            &snaps,
            &lent.handle(0),
            Some((&mut mem, 0)),
            &mut job,
            &StampStats::default(),
        );
        prover += started.elapsed();
        let started = std::time::Instant::now();
        {
            let mut snaps = snaps.lock().unwrap();
            for (out, binding) in job.out.into_iter().flatten().zip(&bindings) {
                let TexSet::Miss(_, _, changed) = out.frag else {
                    panic!("every set declines on its changed range");
                };
                snaps.note_compare_changed(&changed);
                let ctx = ctx_over(&mut regs, &mut vfp, &mut mem);
                let pixels = snaps.get_or_read(&ctx, binding.addr, LEN);
                let tex = crate::capture::BoundTexture {
                    unit: 0,
                    base_format: 0x0c,
                    swizzle: 0,
                    tex_type: 3,
                    width: 64,
                    height: 64,
                    stride: 256,
                    faces: 1,
                    face_bytes: LEN as u32,
                    levels: 1,
                    declared_levels: 1,
                    data_addr: binding.addr,
                    pixels,
                    pixels_id: 7,
                    u_addr_mode: 0,
                    v_addr_mode: 0,
                    lod_bias: 0,
                    lod_min: 0,
                    min_filter: 0,
                    mag_filter: 0,
                    mip_filter: 0,
                    gamma: 0,
                    yuv_profile: 0,
                };
                let entry = DecodedEntry {
                    res: Ok(tex.clone()),
                    snap: Some((binding.addr, LEN)),
                    valid_scene: snaps.scene_seq,
                    stamp: snaps.proof_stamp((binding.addr, LEN)),
                    used_frame: snaps.frame_seq,
                    palette: None,
                };
                snaps.decoded.insert((binding.addr, words), entry);
                let key = fold_set_key(9, std::slice::from_ref(binding));
                snaps.set_insert(key, 9, std::slice::from_ref(binding), vec![tex].into());
            }
        }
        build += started.elapsed();
    }
    eprintln!(
        "compare carried bench (local synthetic): {SCENES} scenes of {SETS} changed 128 KiB ranges, prover {prover:?}, establishment {build:?}, borrows {}, protects {}",
        c.borrows.get(),
        c.protects.get()
    );
}
