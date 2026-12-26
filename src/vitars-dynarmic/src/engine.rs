//! Scheduler/service integration: `DynarmicEngine` implements the
//! runtime's `GuestEngine`/`GuestThread` seam over the safe backend,
//! so the existing `Scheduler` policy and `ImportDispatch` service
//! layer run unchanged. Retail boot runs on this engine; there is
//! no fallback.
//!
//! Import and redirect stubs are trapped in `read_code32`, never by
//! patching guest memory, so data reads of a stub (and of the word
//! after it) still see the real bytes. Fetching a stub synthesizes
//! one word that decodes as an SVC in both instruction sets: the low
//! halfword is a Thumb `svc` and the whole word is an ARM `svc`, so
//! a stub entered by Thumb `bl`, ARM `bl`, either `blx`, a tail
//! branch or a veneer traps the same way. The SVC immediate is only
//! a trap-kind marker; the stub's identity comes from the PC Dynarmic
//! reports past the SVC (stub+2 in Thumb, stub+4 in ARM), so import
//! indices are not limited by any immediate width. A redirect trap
//! jumps to its target with every register (lr and r12 included)
//! preserved; an extern trap dispatches the import and returns
//! through lr. A Continue import dispatches and a redirect jumps
//! inside the SVC callback, so execution resumes in the same run
//! (`VITARS_INLINE_IMPORTS=0` restores an exit per import and
//! redirect; a redirect after guest code writes still halts for
//! invalidation); a
//! non-Continue outcome dispatches there too and halts with the
//! outcome recorded for the resume to apply. Entry return uses a
//! sentinel address outside guest memory with the same dual-mode
//! trap, so `mov pc, lr` in Thumb
//! returns just like `bx lr` / `pop {pc}`.
//!
//! Memory coherence matches the old engine as far as a JIT cache
//! allows. The exclusive monitor is cleared at every resume start
//! (the old engine's per-resume `CLREX`), so a load-exclusive record
//! never survives a context switch. Writes that overlap a word
//! code has actually been fetched from -- guest stores, and host
//! writes through the dispatch memory -- are tracked as coalesced
//! ranges and the compiled blocks covering them are invalidated
//! on every thread before execution next resumes. A write to data
//! sharing a page with code invalidates nothing: page-granular
//! invalidation broadcast to every thread forced whole working
//! sets to retranslate for stores no block covered. CP15 I-cache
//! maintenance and ISB
//! invalidate and continue inside the resume. A guest that patches
//! code and branches to it with no boundary in between, or with
//! cache maintenance but no following ISB, can still reach the
//! stale block for the rest of that run, as it could on hardware
//! without the full maintenance sequence; the old engine never saw
//! such a patch at all.
//!
//! Data accesses go through Dynarmic's page table for whole guest
//! pages that have never been fetched as code: compiled code loads
//! the entry on every access and falls back to the checked
//! callbacks on a null entry. Fetching a page nulls its entry
//! first, so every store to a code page still records its dirty
//! range exactly as in the callback-only model, and accesses
//! straddling a page boundary always take the callback path. Only
//! a page-aligned guest base gets a table; anything else keeps the
//! callback-only model unchanged.
//!
//! The guest memory itself is shared, not locked: one stable
//! allocation every backend's page table points into and every
//! host access reaches through the same raw pointer, with no lock
//! held across a resume (see `SharedGuestMem`). A resume therefore
//! never blocks a host read or write, a watchdog sample, or - the
//! SMP substrate this lays - another guest thread's resume on
//! another host thread. What still serializes is the host: import
//! dispatch takes the host lock per call, never across a resume,
//! and the scheduler still runs its one-at-a-time baton. Guest
//! bytes are hardware-like shared memory, so a plain host copy
//! racing a guest store can tear exactly as a device read would;
//! the words that must not tear go through the SeqCst/CAS forms.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use vitars_core::host_calls::{
    GuestMemory as RuntimeMemory, SliceMemory, StampActivity, StampHandle, StampMap, cas_u8_bytes,
    cas_u16_bytes, cas_u32_bytes, cas_u64_bytes, dirty_runs_from_pages, load_u32_bytes,
    store_u32_bytes,
};
use vitars_core::sched::{
    FiberEnd, GuestEngine, GuestThread, Stop, StopHandle, ThreadHandle, ThreadStep,
};
use vitars_core::vita::fast_imports::{self, FastImport};
use vitars_core::{ImportDispatch, Reentry, SvcOutcome};

use crate::backend::{
    DEFAULT_CODE_CACHE, DynarmicBackend, JitHandle, Monitor, PAGE_TABLE_PAGE_BYTES, PageTable,
};
use crate::{
    CpuBackend, CpuState, Exit, GuestMemory, HintKind, MemFault, SvcAction, SvcState,
};

mod resolver_memory;

pub use resolver_memory::ResolverMemory;

/// Guest address of the return sentinel; outside every Vita mapping.
const RETURN_ADDR: u32 = 0xFFFF_0000;
/// CPSR IT-state bits ([26:25] and [15:10]). A trap that transfers
/// control to a fresh guest function (redirect target, guest call,
/// EXIT handler, next sequence entry) must not leak the caller's
/// IT predication into it.
const CPSR_IT_MASK: u32 = 0x0600_FC00;

/// Which synthesized trap an SVC came from. Each kind has one word
/// that is an SVC in both modes: low halfword `0xDFxx` is Thumb
/// `svc #xx`, and the full word `0xEFyyDFxx` is ARM `svc #0xYYDFXX`.
/// The immediates are markers only; identity comes from the PC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrapKind {
    Extern,
    Redirect,
    Return,
}

impl TrapKind {
    fn thumb_imm(self) -> u32 {
        match self {
            TrapKind::Extern => 0xA5,
            TrapKind::Redirect => 0x5A,
            TrapKind::Return => 0x3C,
        }
    }
    fn arm_imm(self) -> u32 {
        match self {
            TrapKind::Extern => 0x5A_DFA5,
            TrapKind::Redirect => 0xA5_DF5A,
            TrapKind::Return => 0xC3_DF3C,
        }
    }
    /// The synthesized fetch word at a stub (or the return sentinel).
    fn word(self) -> u32 {
        0xEF00_0000 | self.arm_imm()
    }
    fn from_imm(imm: u32, thumb: bool) -> Option<Self> {
        [TrapKind::Extern, TrapKind::Redirect, TrapKind::Return]
            .into_iter()
            .find(|kind| {
                imm == if thumb {
                    kind.thumb_imm()
                } else {
                    kind.arm_imm()
                }
            })
    }
}

/// Stub-address map with a cheap integer hasher: the keys are
/// guest stub addresses, classified once an import, and the
/// default SipHash cost more than the lookup it guarded. The
/// mixer is MurmurHash3's finalizer, which avalanches the
/// clustered, aligned stub addresses across the buckets.
type TrapMap<V> = HashMap<u32, V, std::hash::BuildHasherDefault<TrapHasher>>;

#[derive(Default)]
struct TrapHasher(u64);

impl TrapHasher {
    fn mix(mut x: u64) -> u64 {
        x ^= x >> 32;
        x = x.wrapping_mul(0xd6e8_feb8_6659_fd93);
        x ^= x >> 32;
        x = x.wrapping_mul(0xd6e8_feb8_6659_fd93);
        x ^ (x >> 32)
    }
}

impl std::hash::Hasher for TrapHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u32(u32::from(byte));
        }
    }
    fn write_u32(&mut self, n: u32) {
        self.0 = Self::mix(self.0 ^ u64::from(n));
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = Self::mix(self.0 ^ n);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// One classified SVC trap, carrying what its handler needs
/// so classification is the only map lookup an import pays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SvcTrap {
    Return,
    Extern(u32),
    Redirect(u32, bool),
}

/// Classify an SVC exit: the immediate names the trap kind,
/// the stub address its identity. A genuine guest SVC, or a
/// marker immediate at an address that is not that kind of
/// stub, is not a trap.
fn classify_trap(
    imm: u32,
    thumb: bool,
    stub: u32,
    externs: &TrapMap<u32>,
    redirects: &TrapMap<(u32, bool)>,
) -> Option<SvcTrap> {
    match TrapKind::from_imm(imm, thumb)? {
        TrapKind::Return => (stub == RETURN_ADDR).then_some(SvcTrap::Return),
        TrapKind::Extern => externs.get(&stub).map(|&index| SvcTrap::Extern(index)),
        TrapKind::Redirect => redirects
            .get(&stub)
            .map(|&(target, thumb)| SvcTrap::Redirect(target, thumb)),
    }
}

/// Default preemption quantum in guest instructions, matching the
/// runtime's ARM quantum for the game clock.
pub const DEFAULT_QUANTUM_TICKS: u64 = 506_586;
/// First-N breadcrumbs (spawns, import dispatches) on the status log:
/// enough to see how far a title got before dying in its first
/// seconds, bounded so a healthy run stays quiet.
const BREADCRUMB_LIMIT: u64 = 8;

/// Guest page size for the code-page map. A write only needs
/// compiled-code invalidation if it touches a page code has been
/// fetched from; every other store (the overwhelming majority)
/// costs one bitmap test and records nothing.
const CODE_PAGE_BYTES: usize = PAGE_TABLE_PAGE_BYTES;
/// Cap on tracked dirty ranges between boundaries. Past it the
/// whole code cache is dropped instead: bounded bookkeeping, and a
/// guest scattering stores over that many code ranges has made
/// range invalidation the expensive option anyway.
const MAX_DIRTY_RANGES: usize = 512;

/// Coalesced `[start, end)` guest ranges written since the last
/// boundary, restricted to code pages by the caller.
#[derive(Default)]
struct DirtyRanges {
    ranges: Vec<(u32, u32)>,
    overflow: bool,
}

impl DirtyRanges {
    fn record(&mut self, addr: u32, len: usize) {
        if self.overflow || len == 0 {
            return;
        }
        let start = addr;
        let end = addr.saturating_add(len.min(u32::MAX as usize) as u32);
        // Stores cluster: merge with the last range when they touch
        // or overlap in either direction (ascending copies, stack
        // pushes), which keeps sequential patching at one range.
        if let Some(last) = self.ranges.last_mut()
            && start <= last.1
            && end >= last.0
        {
            last.0 = last.0.min(start);
            last.1 = last.1.max(end);
            return;
        }
        if self.ranges.len() >= MAX_DIRTY_RANGES {
            self.overflow = true;
            self.ranges.clear();
            return;
        }
        self.ranges.push((start, end));
    }

    fn is_empty(&self) -> bool {
        !self.overflow && self.ranges.is_empty()
    }
}

/// Does `[addr, addr + len)` touch a page marked in `code_pages`
/// (one bit per `CODE_PAGE_BYTES` page of the guest region)?
fn touches_code_page(code_pages: &[AtomicU64], base: u32, addr: u32, len: usize) -> bool {
    let Some(off) = addr.checked_sub(base).map(|o| o as usize) else {
        return false;
    };
    if len == 0 || off >= code_pages.len() * 64 * CODE_PAGE_BYTES {
        return false;
    }
    let first = off / CODE_PAGE_BYTES;
    let last = (off + len - 1) / CODE_PAGE_BYTES;
    (first..=last).any(|page| {
        code_pages
            .get(page / 64)
            .is_some_and(|word| word.load(Ordering::Relaxed) >> (page % 64) & 1 != 0)
    })
}

/// Words code has been fetched from, one bit per aligned
/// word in sparse per-page bitmaps: the exact set a write
/// must overlap before compiled blocks covering it are
/// invalidated. A page bitmap is 128 bytes and only pages
/// code was fetched from allocate one. Fetches mark
/// through a per-view cached page, so a sequential
/// translation takes the map lock once a page, not once a
/// word; writes judge overlap under the lock, and only
/// after the code-page bitmap already said the page held
/// code at all.
#[derive(Default)]
struct FetchedCode {
    pages: Mutex<HashMap<u32, Arc<[AtomicU64; 16]>>>,
}

impl FetchedCode {
    fn page(&self, addr: u32) -> Arc<[AtomicU64; 16]> {
        let key = addr / CODE_PAGE_BYTES as u32;
        let mut pages = self.pages.lock().unwrap_or_else(|e| e.into_inner());
        pages
            .entry(key)
            .or_insert_with(|| Arc::new(std::array::from_fn(|_| AtomicU64::new(0))))
            .clone()
    }

    /// Whether `[addr, addr + len)` overlaps any fetched
    /// word. Exact at word granularity: a write between
    /// fetched words, or in a code page's data, is not an
    /// overlap however near the code it lands.
    fn overlaps(&self, addr: u32, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let end = (addr as u64).saturating_add(len as u64);
        let pages = self.pages.lock().unwrap_or_else(|e| e.into_inner());
        let mut at = addr as u64;
        while at < end {
            let page = (at / CODE_PAGE_BYTES as u64) as u32;
            let page_end = (page as u64 + 1) * CODE_PAGE_BYTES as u64;
            let seg_end = end.min(page_end);
            if let Some(words) = pages.get(&page) {
                let first = ((at % CODE_PAGE_BYTES as u64) / 4) as usize;
                let last = (((seg_end - 1) % CODE_PAGE_BYTES as u64) / 4) as usize;
                for slot in first..=last {
                    let word = words[slot / 64].load(Ordering::Relaxed);
                    let lo = if slot == first { slot % 64 } else { 0 };
                    let hi = if slot == last { slot % 64 } else { 63 };
                    let mask = if hi == 63 {
                        u64::MAX << lo
                    } else {
                        ((1u64 << (hi + 1)) - 1) & (u64::MAX << lo)
                    };
                    if word & mask != 0 {
                        return true;
                    }
                }
            }
            at = seg_end;
        }
        false
    }
}

/// Who wrote the bytes an invalidation answers, counted
/// beside the ranges so the frame line names the writer
/// forcing retranslation instead of only its volume.
#[derive(Clone, Copy, PartialEq, Eq)]
enum InvalWriter {
    Guest,
    Host,
    Maintenance,
}

/// Guest-store tracking for the snapshot layer: one epoch byte
/// per guest page, the same map the core's `GuestMemory` stamp
/// contract describes. Guest stores through the page table
/// bypass every callback, so a range the host has proved
/// current is protected by unmapping its pages; the first
/// access to a protected page stamps it at the current epoch
/// and remaps it (a load stamps too - conservative, and the
/// re-read it costs is one page). Pages never protected need
/// no stamp: no proof covers them. Host writes stamp directly.
///
/// Stamp landing is accounted per span of pages
/// (`in_flight`/`completed` per bucket, see `StampMap` in
/// the core): a writer over an armed page
/// registers the buckets its ranges stamp with
/// [`DirtyTracker::begin_stamp_ranges`] before it
/// loads the epoch or touches a byte, stamps before its bytes
/// land, and completes the guard only after both have landed.
/// A proof validates only the buckets its own range scans,
/// so a landing elsewhere in the region - the guest running
/// beside the proving worker - declines nothing.
/// A writer over no armed page registers nothing and stamps
/// nothing, rechecking the flags behind a fence in case an
/// establishment armed one while its bytes landed (see
/// [`DirtyTracker::write_stamped_ranges`]). The epoch, the page
/// stamps and the accounting are all `SeqCst`, so the proof
/// code's activity check either sees a stamper that overlapped
/// its scan or the stamper's epoch load is ordered after the
/// advance that produced the recorded stamp. The `protected`
/// flags are `SeqCst` on every transition path (the first
/// code fetch, `protect_range`, `note_access`) and the page
/// table's map/unmap stores are `SeqCst` with them, so the
/// fetch-versus-remap race below is decided in one total
/// order rather than by store visibility on the device; the
/// transitions that flip them - `protect_range` setting a flag
/// with its unmap, `note_access` clearing one with its remap -
/// are serialized by `protect_lock`: with guest threads resumed
/// concurrently, an interleaved set/clear could otherwise leave
/// a page mapped with its flag set (stores bypassing the stamp)
/// or unmapped with its flag clear (callback stores stamping
/// nothing). The lock is taken only on a transition, never on
/// the unprotected access path and never across a resume, and
/// nothing inside it takes the host lock, so a dispatch holding
/// the host lock and protecting a range cannot deadlock against
/// a guest access holding it. The proving worker never reads
/// the flags at all. Registered stack pages are a bitmask
/// beside the stamps, one word per 64 pages, set once per
/// page and never cleared - not a stamp, so no epoch advance,
/// wrap, rebase, host write or access trap can renumber or
/// overwrite them away. A word, not a flag a page: the proof
/// scans read it beside every page's stamp, and a flag array
/// charged one `SeqCst` load a page - as many again as the
/// stamps themselves, over the logged frame's 535 ranges of
/// 32 pages a present - to answer what one word load a range
/// answers for the stacks that are nowhere near it.
struct DirtyTracker {
    stamps: Vec<AtomicU8>,
    protected: Vec<AtomicBool>,
    /// Serializes protected-flag transitions with their page
    /// table map/unmap; see the type docs.
    protect_lock: Mutex<()>,
    /// Stack pages, one bit a page: page `p` is bit `p % 64`
    /// of word `p / 64`.
    stack_masks: Vec<AtomicU64>,
    // Registered stack page ranges, sorted and coalesced
    stack_ranges: Mutex<Vec<(usize, usize)>>,
    epoch: AtomicU8,
    /// Stamp-landing accounting, one bucket per
    /// [`STAMP_BUCKET_PAGES`] pages.
    buckets: Vec<StampBucket>,
}

/// Pages per landing-accounting bucket: 64 pages is a
/// 256 KiB span, so a proof reads a bucket or two per
/// texture-sized range and a writer registers one bucket
/// per span it stamps - the same three `SeqCst`
/// read-modify-writes a small landing always paid, now
/// charged only against proofs over that span. A landing
/// merely neighbouring a proof inside its bucket still
/// declines it, which is safe; a landing in another bucket
/// cannot stamp a page the proof scans.
const STAMP_BUCKET_PAGES: usize = 64;

/// One bucket's landing accounting.
struct StampBucket {
    /// Landings registered over this span, not yet completed.
    in_flight: AtomicU64,
    /// Landings completed over this span since construction.
    completed: AtomicU64,
}

/// One registered stamp landing, over the bucket spans its
/// ranges stamp. Dropping it completes the landing: every
/// completion count moves before any in-flight count drops,
/// so a proof reading activity either side of its scan
/// cannot miss a landing that overlapped it. Spans are
/// inline - a landing allocates nothing; a writer naming
/// more ranges than fit registers the one span covering
/// them all, which declines more proofs and no fewer.
struct StampGuard<'a> {
    tracker: &'a DirtyTracker,
    spans: [(u32, u32); 16],
    count: usize,
}

impl Drop for StampGuard<'_> {
    fn drop(&mut self) {
        for &(first, last) in &self.spans[..self.count] {
            for bucket in &self.tracker.buckets[first as usize..=last as usize] {
                bucket.completed.fetch_add(1, Ordering::SeqCst);
            }
        }
        for &(first, last) in &self.spans[..self.count] {
            for bucket in &self.tracker.buckets[first as usize..=last as usize] {
                bucket.in_flight.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }
}

impl DirtyTracker {
    fn new(mem_len: usize) -> Self {
        let pages = mem_len.div_ceil(CODE_PAGE_BYTES);
        Self {
            stamps: (0..pages).map(|_| AtomicU8::new(0)).collect(),
            protected: (0..pages).map(|_| AtomicBool::new(false)).collect(),
            protect_lock: Mutex::new(()),
            stack_masks: (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            stack_ranges: Mutex::new(Vec::new()),
            epoch: AtomicU8::new(1),
            buckets: (0..pages.div_ceil(STAMP_BUCKET_PAGES))
                .map(|_| StampBucket {
                    in_flight: AtomicU64::new(0),
                    completed: AtomicU64::new(0),
                })
                .collect(),
        }
    }

    fn page_range(&self, off: usize, len: usize) -> Option<(usize, usize)> {
        if len == 0 || self.stamps.is_empty() {
            return None;
        }
        let first = off / CODE_PAGE_BYTES;
        let last = ((off + len - 1) / CODE_PAGE_BYTES).min(self.stamps.len() - 1);
        (first <= last).then_some((first, last))
    }

    /// Register a stamp landing over the buckets `ranges`
    /// stamp. The guard must be taken before the epoch is
    /// loaded or any covered byte is written, and held until
    /// the stamp and the bytes have both landed; a range
    /// naming no page of the region stamps nothing and
    /// registers nothing.
    fn begin_stamp_ranges(&self, ranges: &[(usize, usize)]) -> StampGuard<'_> {
        let mut spans = [(0u32, 0u32); 16];
        let mut count = 0usize;
        for &(off, len) in ranges {
            let Some((first, last)) = self.page_range(off, len) else {
                continue;
            };
            let span = (
                (first / STAMP_BUCKET_PAGES) as u32,
                (last / STAMP_BUCKET_PAGES) as u32,
            );
            if count == spans.len() {
                // More ranges than the guard holds inline:
                // one span covering them all.
                let (mut first, mut last) = span;
                for &(off, len) in ranges {
                    if let Some((f, l)) = self.page_range(off, len) {
                        first = first.min((f / STAMP_BUCKET_PAGES) as u32);
                        last = last.max((l / STAMP_BUCKET_PAGES) as u32);
                    }
                }
                return self.register_spans(&[(first, last)]);
            }
            spans[count] = span;
            count += 1;
        }
        // Coalesce overlapping and neighbouring spans, so a
        // bucket a landing covers twice is registered once:
        // its completion then moves the count by one landing,
        // as the whole-map accounting always did.
        spans[..count].sort_unstable();
        let mut merged = 0usize;
        for i in 0..count {
            if merged > 0 && spans[i].0 <= spans[merged - 1].1 + 1 {
                spans[merged - 1].1 = spans[merged - 1].1.max(spans[i].1);
            } else {
                spans[merged] = spans[i];
                merged += 1;
            }
        }
        self.register_spans(&spans[..merged])
    }

    fn register_spans(&self, spans: &[(u32, u32)]) -> StampGuard<'_> {
        let mut guard = StampGuard {
            tracker: self,
            spans: [(0, 0); 16],
            count: spans.len(),
        };
        guard.spans[..spans.len()].copy_from_slice(spans);
        for &(first, last) in spans {
            for bucket in &self.buckets[first as usize..=last as usize] {
                bucket.in_flight.fetch_add(1, Ordering::SeqCst);
            }
        }
        guard
    }

    /// The landing accounting over `[off, off + len)`, the
    /// page below included as the scan folds it in. Read
    /// in-flight first across every bucket, then completed:
    /// a landing that completes between the passes has
    /// already moved `completed` before it dropped
    /// `in_flight`, so the second pass cannot miss it.
    fn activity_range(&self, off: usize, len: usize) -> StampActivity {
        let Some((first, last)) = self.page_range(off, len) else {
            return StampActivity::default();
        };
        let first = first.saturating_sub(1) / STAMP_BUCKET_PAGES;
        let last = last / STAMP_BUCKET_PAGES;
        self.activity_buckets(first, last)
    }

    /// The whole-map landing accounting: every bucket summed,
    /// in-flight first as [`Self::activity_range`] reads.
    fn activity(&self) -> StampActivity {
        if self.buckets.is_empty() {
            return StampActivity::default();
        }
        self.activity_buckets(0, self.buckets.len() - 1)
    }

    fn activity_buckets(&self, first: usize, last: usize) -> StampActivity {
        let in_flight = self.buckets[first..=last]
            .iter()
            .map(|b| b.in_flight.load(Ordering::SeqCst))
            .sum();
        let completed = self.buckets[first..=last]
            .iter()
            .map(|b| b.completed.load(Ordering::SeqCst))
            .sum();
        StampActivity {
            in_flight,
            completed,
        }
    }

    fn epoch(&self) -> u8 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Register `[off, off + len)` as guest stack - see
    /// `GuestMemory::note_stack_range` in the core. Only pages
    /// no earlier registration covered are flagged, under a
    /// landing guard, so a proof a new stack overlaps declines
    /// on the accounting; a covered range is no landing at
    /// all, which is what stops every epoch arm declining the
    /// proofs it overlaps.
    fn note_stack_range(&self, off: usize, len: usize) {
        let Some((first, last)) = self.page_range(off, len) else {
            return;
        };
        let mut ranges = self.stack_ranges.lock().unwrap_or_else(|e| e.into_inner());
        // Uncovered subranges
        let mut fresh: Vec<(usize, usize)> = Vec::new();
        let mut at = first;
        for &(a, b) in ranges.iter() {
            if b < at {
                continue;
            }
            if a > last {
                break;
            }
            if a > at {
                fresh.push((at, (a - 1).min(last)));
            }
            at = at.max(b + 1);
            if at > last {
                break;
            }
        }
        if at <= last {
            fresh.push((at, last));
        }
        if fresh.is_empty() {
            return;
        }
        let fresh_bytes: Vec<(usize, usize)> = fresh
            .iter()
            .map(|&(a, b)| (a * CODE_PAGE_BYTES, (b - a + 1) * CODE_PAGE_BYTES))
            .collect();
        let _guard = self.begin_stamp_ranges(&fresh_bytes);
        for &(a, b) in &fresh {
            let mut page = a;
            while page <= b {
                let word = page / 64;
                let last_in_word = ((word + 1) * 64 - 1).min(b);
                let bits = (u64::MAX << (page % 64)) & (u64::MAX >> (63 - last_in_word % 64));
                self.stack_masks[word].fetch_or(bits, Ordering::SeqCst);
                page = last_in_word + 1;
            }
        }
        // Coalesce
        ranges.push((first, last));
        ranges.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        for (a, b) in ranges.drain(..) {
            match merged.last_mut() {
                Some((_, end)) if a <= *end + 1 => *end = (*end).max(b),
                _ => merged.push((a, b)),
            }
        }
        *ranges = merged;
    }

    /// Stamp `[off, off + len)` at the current epoch, under a
    /// guard the caller holds across its byte write as well.
    fn stamp_range_held(&self, _guard: &StampGuard<'_>, off: usize, len: usize) {
        let epoch = self.epoch();
        if let Some((first, last)) = self.page_range(off, len) {
            for page in first..=last {
                self.stamps[page].store(epoch, Ordering::SeqCst);
            }
        }
    }

    /// Whether any page of `[off, off + len)` is armed: a
    /// snapshot establishment protected it and no guest access
    /// has stamped and unprotected it since.
    fn range_protected(&self, off: usize, len: usize) -> bool {
        self.page_range(off, len).is_some_and(|(first, last)| {
            self.protected[first..=last]
                .iter()
                .any(|flag| flag.load(Ordering::SeqCst))
        })
    }

    /// Run `write` over `ranges` with the stamp discipline a
    /// host or fast-import write owes the snapshot layer.
    ///
    /// A range touching an armed page stamps before its bytes
    /// under one registered landing, exactly as every write
    /// once did. A write touching no armed page registers no
    /// landing and stamps nothing: no live snapshot can call
    /// those bytes clean over it. A snapshot covering a page
    /// armed it before reading it, so an unarmed page either
    /// has no snapshot, or a guest access since the
    /// establishment stamped it at or after the recorded
    /// stamp and every proof already reads it dirty. The one
    /// race left is an establishment arming while the bytes
    /// land: the write rechecks after a `SeqCst` fence (the
    /// Dekker pair with the fence `protect_range` ends on)
    /// and stamps then, at an epoch at or after the stamp
    /// that establishment records, so its next proof re-reads;
    /// an arm after the recheck reads the written bytes. The
    /// landing accounting and its three `SeqCst` read-modify-
    /// writes per write are therefore paid only where a proof
    /// could actually be fooled.
    fn write_stamped_ranges<T>(&self, ranges: &[(usize, usize)], write: impl FnOnce() -> T) -> T {
        if ranges
            .iter()
            .any(|&(off, len)| self.range_protected(off, len))
        {
            let guard = self.begin_stamp_ranges(ranges);
            for &(off, len) in ranges {
                self.stamp_range_held(&guard, off, len);
            }
            let done = write();
            drop(guard);
            return done;
        }
        let done = write();
        std::sync::atomic::fence(Ordering::SeqCst);
        if ranges
            .iter()
            .any(|&(off, len)| self.range_protected(off, len))
        {
            let guard = self.begin_stamp_ranges(ranges);
            for &(off, len) in ranges {
                self.stamp_range_held(&guard, off, len);
            }
            drop(guard);
        }
        done
    }

    /// [`write_stamped_ranges`](Self::write_stamped_ranges)
    /// for the one-range writes.
    fn write_stamped<T>(&self, off: usize, len: usize, write: impl FnOnce() -> T) -> T {
        self.write_stamped_ranges(&[(off, len)], write)
    }

    /// Stamp an authored picture's range at the current
    /// epoch, before the caller bumps it - see
    /// `GuestMemory::stamp_authored_range` in the core. The
    /// armed-page gate and the whole-range stamp are the old
    /// host write's own (`write_stamped_ranges`): a range
    /// touching no armed page has no clean proof to dirty and
    /// registers no landing. The guard completes at the
    /// stamp; the bytes land after the bump and arm, under
    /// the snapshot lock, and a store after that arm stamps
    /// the bumped epoch the authored write leaves alone.
    fn stamp_authored_range(&self, off: usize, len: usize) {
        if self.range_protected(off, len) {
            let guard = self.begin_stamp_ranges(&[(off, len)]);
            self.stamp_range_held(&guard, off, len);
            drop(guard);
        }
    }

    /// Whether any page `first..=last` is registered stack:
    /// one mask word load per 64 pages spanned, where the
    /// flag array paid one a page.
    fn stack_in_pages(&self, first: usize, last: usize) -> bool {
        let (first_word, last_word) = (first / 64, last / 64);
        // The common range sits in one word: one load, one
        // mask, no iterator.
        if first_word == last_word {
            let bits = (u64::MAX << (first % 64)) & (u64::MAX >> (63 - last % 64));
            return self.stack_masks[first_word].load(Ordering::SeqCst) & bits != 0;
        }
        self.stack_masks[first_word..=last_word]
            .iter()
            .enumerate()
            .any(|(i, mask)| {
                let word = first_word + i;
                let lo = if word == first_word { first % 64 } else { 0 };
                let hi = if word == last_word { last % 64 } else { 63 };
                let bits = (u64::MAX << lo) & (u64::MAX >> (63 - hi));
                mask.load(Ordering::SeqCst) & bits != 0
            })
    }

    fn dirty_since(&self, off: usize, len: usize, stamp: u8) -> Option<bool> {
        if len == 0 {
            return Some(false);
        }
        let (first, last) = self.page_range(off, len)?;
        // One page below too: a store stamps the page it starts
        // in and may reach into the next.
        let first = first.saturating_sub(1);
        Some(
            self.stack_in_pages(first, last)
                || self.stamps[first..=last]
                    .iter()
                    .any(|s| s.load(Ordering::SeqCst) >= stamp),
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
        let (first, last) = self.page_range(off, len)?;
        // The stack mask words covering the scan's first two
        // words are read once and captured by value: a
        // texture-sized range spans at most two, so it pays
        // two mask loads whole, not a flag load a page beside
        // the stamp load. A wider range loads its later words
        // page by page, still half the old loads. A stack
        // registering mid-scan is a landing: the activity
        // accounting declines the recording it overlaps, and
        // the next proof reads the mask and declines dirty,
        // exactly as a registration landing after the scan
        // of its page did under the flag array.
        let word_start = first.saturating_sub(1) & !63;
        let mask_at = |word: usize| {
            self.stack_masks
                .get(word)
                .map_or(0, |m| m.load(Ordering::SeqCst))
        };
        let masks = [
            mask_at(word_start / 64),
            if last - word_start >= 64 {
                mask_at(word_start / 64 + 1)
            } else {
                0
            },
        ];
        // No stack anywhere near the range - the ordinary
        // texture: the scan is the stamp loads alone, with no
        // mask test a page.
        if masks == [0, 0] && last - word_start < 128 {
            dirty_runs_from_pages(
                first,
                last,
                off,
                len,
                stamp,
                |page| {
                    self.stamps
                        .get(page)
                        .map_or(0, |s| s.load(Ordering::SeqCst))
                },
                out,
            );
            return Some(());
        }
        dirty_runs_from_pages(
            first,
            last,
            off,
            len,
            stamp,
            |page| {
                let mask = match page.wrapping_sub(word_start) {
                    0..64 => masks[0],
                    64..128 => masks[1],
                    _ => mask_at(page / 64),
                };
                if mask & (1u64 << (page % 64)) != 0 {
                    u8::MAX
                } else {
                    self.stamps
                        .get(page)
                        .map_or(0, |s| s.load(Ordering::SeqCst))
                }
            },
            out,
        );
        Some(())
    }

    fn bump_epoch(&self) -> Option<(u8, bool)> {
        let next = self.epoch().wrapping_add(1);
        if next == 0 || next == u8::MAX {
            for s in &self.stamps {
                s.store(0, Ordering::SeqCst);
            }
            self.epoch.store(1, Ordering::SeqCst);
            return Some((1, true));
        }
        self.epoch.store(next, Ordering::SeqCst);
        Some((next, false))
    }

    fn rebase_epoch(&self, floor: u8) -> Option<u8> {
        for s in &self.stamps {
            let v = s.load(Ordering::SeqCst);
            s.store(
                if v >= floor { v - floor + 1 } else { 0 },
                Ordering::SeqCst,
            );
        }
        let cur = self.epoch();
        let next = if cur >= floor { cur - floor + 1 } else { 1 };
        self.epoch.store(next, Ordering::SeqCst);
        Some(next)
    }
}

/// The lendable stamp map: the tracker alone, atomics only.
/// Every operation is the tracker's own and none touches guest
/// memory, so a proving worker may hold the snapshot lock and
/// still never wait on a guest resume.
struct EngineStampMap(Arc<DirtyTracker>);

impl StampMap for EngineStampMap {
    fn dirty_since(&self, off: usize, len: usize, stamp: u8) -> Option<bool> {
        self.0.dirty_since(off, len, stamp)
    }
    fn bump_epoch(&self) -> Option<(u8, bool)> {
        self.0.bump_epoch()
    }
    fn epoch(&self) -> Option<u8> {
        Some(self.0.epoch())
    }
    fn rebase_epoch(&self, floor: u8) -> Option<u8> {
        self.0.rebase_epoch(floor)
    }
    fn note_stack_range(&self, off: usize, len: usize) {
        self.0.note_stack_range(off, len);
    }
    fn stamp_activity(&self) -> StampActivity {
        self.0.activity()
    }
    fn stamp_activity_range(&self, off: usize, len: usize) -> StampActivity {
        self.0.activity_range(off, len)
    }
}

/// Cumulative counters splitting guest wall time the
/// frame line cannot: code fetches (the translation
/// proxy - a warm cache fetches almost nothing, a
/// thrashing or invalidated one refetches its working
/// set), data callbacks (accesses the page table could
/// not serve), invalidation ranges and bytes, whole
/// cache clears, cache-maintenance and ISB exits, and
/// backend runs. Differenced per present beside retired
/// instructions, they name which mechanism a slow guest
/// is paying for instead of guessing one.
#[derive(Default)]
struct GuestStats {
    code_fetches: AtomicU64,
    unique_fetches: AtomicU64,
    inval_guest: AtomicU64,
    inval_host: AtomicU64,
    inval_maintenance: AtomicU64,
    data_callbacks: AtomicU64,
    invalidation_ranges: AtomicU64,
    invalidation_bytes: AtomicU64,
    cache_clears: AtomicU64,
    maintenance_exits: AtomicU64,
    isb_exits: AtomicU64,
    run_exits: AtomicU64,
    /// Imports answered in the engine without the host lock (see
    /// `vitars_core::vita::fast_imports`): the share of the import
    /// count that never crossed, so the frame line can split host
    /// calls from fast ones instead of reading a drop as less work.
    fast_imports: AtomicU64,
    /// Continue imports dispatched inside the SVC callback,
    /// without a JIT exit: beside backend runs and the import
    /// count, the frame line's proof that runs collapsed.
    inline_imports: AtomicU64,
}

/// The one guest memory every thread shares: a stable, word-
/// aligned allocation reached only through its raw pointer, with
/// no lock at any scope. Compiled guest code already loads and
/// stores it directly through the page table, so a lock around
/// the Rust-side accesses never excluded the guest - it only
/// excluded the host, and held across a whole resume it made
/// every host read, watchdog sample and second guest resume wait
/// for the running guest. Removing it is what lets guest threads
/// resume concurrently and the host observe a running guest.
///
/// The allocation is word-backed so a naturally aligned guest
/// word is a naturally aligned host word at any region size: the
/// SeqCst/CAS word forms then always take their atomic path
/// instead of falling back to a plain copy on a small region the
/// allocator happened to place unaligned, which under concurrent
/// guest threads would let two swaps both succeed.
///
/// Views handed out are transient: a `&mut [u8]` over the region
/// for one callback, dispatch or host access, never assumed
/// exclusive - another guest core may store through its page
/// table while it is held, exactly as hardware memory behaves.
/// The allocation is never resized or moved, and it is declared
/// last in [`Shared`] so pooled backends drop before it.
struct SharedGuestMem {
    words: Box<[u64]>,
    len: usize,
}

// SAFETY: the bytes are guest memory, shared by design. Every
// access goes through the raw pointer below, the page table, or
// a transient view; `words` itself is never read or written
// through the box after construction, and the allocation
// outlives every backend that points into it (see `Shared`).
unsafe impl Send for SharedGuestMem {}
unsafe impl Sync for SharedGuestMem {}

impl SharedGuestMem {
    /// Zeroed memory of `len` bytes with `code` seeded at its head.
    fn seeded(len: usize, code: &[u8]) -> Self {
        debug_assert!(code.len() <= len);
        let mem = Self {
            words: vec![0u64; len.div_ceil(8)].into_boxed_slice(),
            len,
        };
        if !code.is_empty() {
            // SAFETY: `code` fits the region by the caller's check.
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), mem.ptr(), code.len());
            }
        }
        mem
    }

    #[cfg(test)]
    fn zeroed(len: usize) -> Self {
        Self::seeded(len, &[])
    }

    fn len(&self) -> usize {
        self.len
    }

    fn ptr(&self) -> *mut u8 {
        self.words.as_ptr() as *mut u8
    }

    /// A transient view of the whole region; see the type docs
    /// for why it is never assumed exclusive.
    #[allow(clippy::mut_from_ref)] // shared guest memory, by design
    fn view_mut(&self) -> &mut [u8] {
        // SAFETY: the allocation is `len` bytes, stable and
        // unmoved for the engine's lifetime.
        unsafe { std::slice::from_raw_parts_mut(self.ptr(), self.len) }
    }

    /// Copy `buf.len()` bytes at `off` into `buf`. The caller has
    /// bounds-checked the range.
    fn read_into(&self, off: usize, buf: &mut [u8]) {
        debug_assert!(off + buf.len() <= self.len);
        // SAFETY: in region by the caller's check; a racing guest
        // store may tear the copy, as a device read would.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr().add(off), buf.as_mut_ptr(), buf.len());
        }
    }

    /// Move `len` bytes from `src` to `dst` with memmove
    /// semantics. The caller has bounds-checked both ranges.
    fn copy_within(&self, src: usize, dst: usize, len: usize) {
        debug_assert!(src + len <= self.len && dst + len <= self.len);
        // SAFETY: both ranges in region by the caller's check.
        unsafe {
            std::ptr::copy(self.ptr().add(src), self.ptr().add(dst), len);
        }
    }
}

/// The process-wide values the fast imports read: the adopted
/// GXM context, the guest clock, the fallback SA bank and the
/// kernel mutex table. They are globals, so they are published
/// here, once, instead of cached per guest thread: a value one
/// thread's host dispatch publishes is the value every other
/// thread's fast form answers next, with no resume boundary in
/// between - the per-thread caches this replaces assumed the
/// cooperative baton, under which no other thread runs while
/// this one does, and SMP cannot keep that assumption.
///
/// Publication is under the host lock, after the dispatch that
/// may have moved a value (context adoption and clock moves
/// inside a handler are dispatch-mediated, so the publish
/// captures them whole). The SA bank and mutex table are placed
/// before the guest runs and never move; the adopted context
/// changes only inside a dispatch. The clock alone also moves
/// outside dispatch - the scheduler's quantum charge, flip and
/// idle jump - so a resume boundary invalidates it and the
/// first clock read of the resume crosses to refill, exactly
/// the drop the per-thread cache had.
#[derive(Default)]
struct FastGlobals {
    gxm_context: AtomicU32,
    /// The published clock plus one; zero is unpublished. One
    /// word, so a snapshot on another core reads a value and
    /// its validity as published together, never a validity
    /// from one publish over a value from another (or over an
    /// invalidation that landed between the two loads the
    /// split form needed). The one unencodable clock,
    /// `u64::MAX`, publishes as unpublished and its reads
    /// fall back whole.
    clock_us: AtomicU64,
    sa_bank: AtomicU32,
    mutex_table: AtomicU32,
}

/// Store only a change. Publish runs after every host-path
/// dispatch, and most dispatches move no global; an unchanged
/// store still takes the cache line exclusive, which under
/// SMP is a coherence round trip against every other core's
/// snapshot for a value they already hold. The compare load
/// is relaxed: publishers are serialized by the host lock,
/// and the one writer outside it (clock invalidation) either
/// lands before the compare and is seen, or after a skipped
/// store and stands, or races a changed store and one of
/// the two single-word values wins whole.
fn store_if_changed(slot: &AtomicU32, value: u32) {
    if slot.load(Ordering::Relaxed) != value {
        slot.store(value, Ordering::SeqCst);
    }
}

impl FastGlobals {
    /// Publish the host's current globals. Called with the host
    /// lock held, after a dispatch.
    fn publish<H: ImportDispatch>(&self, host: &H) {
        store_if_changed(&self.gxm_context, host.gxm_context());
        let clock = host
            .fast_clock_us()
            .and_then(|clock| clock.checked_add(1))
            .unwrap_or(0);
        if self.clock_us.load(Ordering::Relaxed) != clock {
            self.clock_us.store(clock, Ordering::SeqCst);
        }
        store_if_changed(&self.sa_bank, host.sa_bank());
        store_if_changed(&self.mutex_table, host.mutex_table());
    }

    /// Seed the placed-before-the-guest-runs globals at spawn:
    /// the SA bank and the mutex table, which never move. The
    /// adopted context and the clock are not seeded - both are
    /// learned from the first dispatch that publishes them, as
    /// the per-thread caches learned them, so no fast form
    /// answers from a value no dispatch has reported yet.
    fn seed<H: ImportDispatch>(&self, host: &H) {
        self.sa_bank.store(host.sa_bank(), Ordering::SeqCst);
        self.mutex_table.store(host.mutex_table(), Ordering::SeqCst);
    }

    /// Drop the published clock at a resume boundary (see the
    /// type docs).
    fn invalidate_clock(&self) {
        if self.clock_us.load(Ordering::Relaxed) != 0 {
            self.clock_us.store(0, Ordering::SeqCst);
        }
    }

    /// The globals as `fast_imports::plan` takes them. A zero
    /// context, bank or table plans to nothing there, so an
    /// unpublished global needs no separate validity bit; the
    /// clock does, since `None` (spellings disagree) and
    /// `Some(0)` are different answers.
    fn snapshot(&self) -> (Option<u32>, Option<u64>, Option<u32>, Option<u32>) {
        let clock = self.clock_us.load(Ordering::SeqCst).checked_sub(1);
        (
            Some(self.gxm_context.load(Ordering::SeqCst)),
            clock,
            Some(self.sa_bank.load(Ordering::SeqCst)),
            Some(self.mutex_table.load(Ordering::SeqCst)),
        )
    }
}

/// The guest-memory pieces every thread shares, as one
/// lendable bundle: the bytes, their stamp tracker and page
/// table, and the code-invalidation state a write owes. Every
/// piece is already shared (`Arc` over atomics or a mutex taken
/// only on transitions), so cloning the bundle lends the memory
/// itself - a resolver worker's view ([`ResolverMemory`]) holds
/// a clone and reaches the same bytes, stamps and protection
/// the dispatch memory does, with no lock held across a resume
/// for it to wait on. Nothing here names the host, so lending
/// memory never lends the host lock.
#[derive(Clone)]
struct SharedMemory {
    base: u32,
    mem_len: usize,
    /// Pages code has been fetched from, one bit per page. Marked
    /// on fetch, never cleared: a page that once held code may hold
    /// compiled blocks on some thread until they are invalidated.
    code_pages: Arc<[AtomicU64]>,
    /// Fetched words, for exact-overlap invalidation.
    fetched: Arc<FetchedCode>,
    /// Page table over the guest region, when the base is page
    /// aligned. Entries for code pages are nulled on first fetch
    /// (see `read_code32`); the rest point into `mem`, which is
    /// allocated once and never resized, and every backend holds
    /// an `Arc` clone so the table outlives its Jit.
    page_table: Option<Arc<PageTable>>,
    /// Guest-store stamps and page protection (see
    /// [`DirtyTracker`]). Without a page table every access
    /// already callbacks, and the tracker still answers: the
    /// callback stamps protected pages the same way.
    dirty: Arc<DirtyTracker>,
    /// The stamp map as a lendable handle, built once over
    /// `dirty`: proving textures from stamps needs no guest
    /// bytes at all.
    stamp_map: Arc<dyn StampMap + Send + Sync>,
    /// Live backends' handles, for code invalidation broadcasts.
    handles: Arc<Mutex<Vec<JitHandle>>>,
    stats: Arc<GuestStats>,
    /// The shared guest memory, declared last so the page table
    /// above drops before the allocation its entries point into.
    /// A lent view may keep the allocation alive past the
    /// engine's own backends; that is the safe direction, since
    /// every page-table entry then still points at live bytes.
    mem: Arc<SharedGuestMem>,
}

struct Shared<H> {
    host: Arc<Mutex<H>>,
    externs: TrapMap<u32>,
    redirects: TrapMap<(u32, bool)>,
    /// Per-import-index fast form, built at construction from the
    /// import NIDs; empty when `VITARS_FAST_IMPORTS=0` or the caller
    /// supplied no NIDs, which is the host path for everything.
    fast_imports: Vec<Option<FastImport>>,
    /// The published fast-import globals (see [`FastGlobals`]).
    fast_globals: FastGlobals,
    /// Dispatch Continue imports and jump redirects inside the
    /// SVC callback (`VITARS_INLINE_IMPORTS=0` is the arm back to
    /// an exit per import and redirect). Atomic so a front-end can
    /// arm it back between resumes; read once per run.
    inline_imports: AtomicBool,
    thumb_entries: bool,
    /// Finished threads' backends, code cache warm, for the next spawn.
    backend_pool: Mutex<Vec<DynarmicBackend>>,
    monitor: Monitor,
    quantum_ticks: u64,
    code_cache_size: usize,
    /// Breadcrumb counters; see [`BREADCRUMB_LIMIT`].
    spawn_count: AtomicU64,
    import_count: AtomicU64,
    first_run_logged: AtomicBool,
    first_exit_logged: AtomicBool,
    /// The guest-memory bundle, declared last so the pooled
    /// backends above drop before the engine's own reference to
    /// the allocation their page tables point into.
    memory: SharedMemory,
}

impl<H> std::ops::Deref for Shared<H> {
    type Target = SharedMemory;

    fn deref(&self) -> &SharedMemory {
        &self.memory
    }
}

impl SharedMemory {
    fn with_handles(&self, apply: impl Fn(&JitHandle)) {
        let mut handles = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        handles.retain(|h| h.is_alive());
        for handle in handles.iter() {
            apply(handle);
        }
    }

    /// Invalidate compiled code covering `[addr, addr + len)` on
    /// every thread. Queued by Dynarmic and performed before that
    /// thread next runs, so calling this between runs is exact.
    fn note_inval_writer(&self, writer: InvalWriter, ranges: u64) {
        let counter = match writer {
            InvalWriter::Guest => &self.stats.inval_guest,
            InvalWriter::Host => &self.stats.inval_host,
            InvalWriter::Maintenance => &self.stats.inval_maintenance,
        };
        counter.fetch_add(ranges, Ordering::Relaxed);
    }

    /// Invalidate only where the range overlaps a fetched
    /// word: a host write or a maintenance line over data
    /// no block covers broadcasts nothing. Maintenance
    /// over fetched code still broadcasts whole, as
    /// hardware inner-shareable maintenance does.
    fn invalidate_range(&self, addr: u32, len: usize, writer: InvalWriter) {
        // The code-page bitmap first: a fetched word only ever
        // sits in a page the fetch marked, so a range touching
        // no marked page overlaps nothing and the fetched map's
        // lock and hash lookup are spent only where code is.
        if len > 0
            && touches_code_page(&self.code_pages, self.base, addr, len)
            && self.fetched.overlaps(addr, len)
        {
            self.stats
                .invalidation_ranges
                .fetch_add(1, Ordering::Relaxed);
            self.stats
                .invalidation_bytes
                .fetch_add(len as u64, Ordering::Relaxed);
            self.note_inval_writer(writer, 1);
            self.with_handles(|h| h.invalidate(addr, len));
        }
    }

    fn clear_all_caches(&self) {
        self.stats.cache_clears.fetch_add(1, Ordering::Relaxed);
        self.with_handles(|h| h.clear_cache());
    }

    /// Protect rebased `[off, off + len)` for the snapshot
    /// layer: unmap its whole pages so the next guest access
    /// callbacks and stamps. Code pages stay unmapped already
    /// and are never remapped; a partial last page is already
    /// unmapped. Without a page table nothing to unmap - the
    /// callback path stamps protected pages itself.
    ///
    /// A page whose flag is already set is skipped: the flag is
    /// set only here, together with the unmap, and cleared only
    /// in `note_access`, together with the remap (code pages
    /// keep both), so a set flag already means a null entry.
    /// Re-arming a proved range is mostly pages in that state.
    fn protect_range(&self, off: usize, len: usize) {
        let Some((first, last)) = self.dirty.page_range(off, len) else {
            return;
        };
        // One transition lock for the range: a concurrent
        // `note_access` clearing a flag and remapping its page
        // must land wholly before or wholly after this set+unmap.
        let _transition = self
            .dirty
            .protect_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut changed = false;
        for page in first..=last {
            if self.dirty.protected[page].load(Ordering::SeqCst) {
                continue;
            }
            self.dirty.protected[page].store(true, Ordering::SeqCst);
            if let Some(table) = &self.page_table {
                let guest = self.base.wrapping_add((page * CODE_PAGE_BYTES) as u32);
                table.unmap(guest);
            }
            changed = true;
        }
        // The Dekker pair with the fence an unarmed-page write
        // rechecks behind (see `write_stamped_ranges`): the
        // establishment read that follows this arm either sees
        // that write's bytes or the write's recheck sees this
        // arm and stamps. Skip the fence when every page in
        // the range was already armed (no new arm exists).
        if changed {
            std::sync::atomic::fence(Ordering::SeqCst);
        }
    }
}

impl<H> Shared<H> {
    /// Apply the writes tracked since the last boundary. The common
    /// case (no code page touched) takes no lock at all.
    fn invalidate_dirty(&self, dirty: DirtyRanges, writer: InvalWriter) {
        if dirty.is_empty() {
            return;
        }
        if dirty.overflow {
            self.clear_all_caches();
            return;
        }
        self.stats
            .invalidation_ranges
            .fetch_add(dirty.ranges.len() as u64, Ordering::Relaxed);
        self.stats.invalidation_bytes.fetch_add(
            dirty
                .ranges
                .iter()
                .map(|&(start, end)| u64::from(end - start))
                .sum(),
            Ordering::Relaxed,
        );
        self.note_inval_writer(writer, dirty.ranges.len() as u64);
        self.with_handles(|h| {
            for &(start, end) in &dirty.ranges {
                h.invalidate(start, (end - start) as usize);
            }
        });
    }
}

/// Guest memory view handed to the backend for one resume: a
/// transient view of the shared memory (see `SharedGuestMem`),
/// holding no lock, so the resume excludes neither the host nor
/// another guest thread's resume.
struct MemView<'a> {
    bytes: &'a mut [u8],
    base: u32,
    externs: &'a TrapMap<u32>,
    redirects: &'a TrapMap<(u32, bool)>,
    code_pages: &'a [AtomicU64],
    fetched: &'a FetchedCode,
    /// The fetched page this view last marked, so
    /// sequential translation marks words without the
    /// map lock.
    fetched_page: Option<(u32, Arc<[AtomicU64; 16]>)>,
    page_table: Option<&'a PageTable>,
    dirty: &'a DirtyTracker,
    stats: &'a GuestStats,
    /// Writes to code pages this run; invalidated by the caller
    /// when the run returns, before anything executes again.
    code_dirty: DirtyRanges,
}

impl MemView<'_> {
    /// First access to a protected page: stamp it at the
    /// current epoch and remap it, unless it is a code page
    /// (those stay unmapped so stores keep recording dirty
    /// ranges; the stamp still lands on every access).
    ///
    /// The landing is registered before the epoch load, so a
    /// proving worker either declines over it or records a
    /// stamp this access then stamps at or after. The guard
    /// ends when the stamp has landed and the page is remapped,
    /// before the guest's own store: that store and every later
    /// direct store to the page are covered by the landed
    /// stamp, which is at or after every recorded stamp the
    /// page has not yet been scanned against, so no proof can
    /// advance past it clean.
    fn note_access(&self, off: usize, len: usize) {
        let Some((first, last)) = self.dirty.page_range(off, len) else {
            return;
        };
        if !(first..=last).any(|page| self.dirty.protected[page].load(Ordering::SeqCst)) {
            return;
        }
        // Serialize the clear+remap against a concurrent
        // `protect_range` set+unmap (see `DirtyTracker`); the
        // unprotected path above never takes this lock.
        let _transition = self
            .dirty
            .protect_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _guard = self.dirty.begin_stamp_ranges(&[(off, len)]);
        for page in first..=last {
            if !self.dirty.protected[page].load(Ordering::SeqCst) {
                continue;
            }
            self.dirty.stamps[page].store(self.dirty.epoch(), Ordering::SeqCst);
            let code = self
                .code_pages
                .get(page / 64)
                .is_some_and(|w| w.load(Ordering::SeqCst) >> (page % 64) & 1 != 0);
            if code {
                continue;
            }
            self.dirty.protected[page].store(false, Ordering::SeqCst);
            if let Some(table) = self.page_table {
                let guest = self.base.wrapping_add((page * CODE_PAGE_BYTES) as u32);
                // SAFETY: a whole page inside the guest region,
                // which outlives every backend (see `new`); a
                // partial last page was never mapped and its
                // accesses keep faulting in the callbacks.
                if (page + 1) * CODE_PAGE_BYTES <= self.bytes.len() {
                    unsafe {
                        table.map(
                            guest,
                            self.bytes.as_ptr().add(page * CODE_PAGE_BYTES) as *mut u8,
                        );
                    }
                    // A concurrent first fetch from this page sets
                    // its code bit before unmapping; if that fetch
                    // raced this remap, the page must end unmapped
                    // and protected again, or stores to fetched
                    // code would bypass dirty-range recording. If
                    // the fetch lands after this recheck, its own
                    // unmap is the last word instead.
                    let code_now = self
                        .code_pages
                        .get(page / 64)
                        .is_some_and(|w| w.load(Ordering::SeqCst) >> (page % 64) & 1 != 0);
                    if code_now {
                        table.unmap(guest);
                        self.dirty.protected[page].store(true, Ordering::SeqCst);
                    }
                }
            }
        }
    }

    fn slice(&self, addr: u32, len: usize) -> Result<&[u8], MemFault> {
        self.stats.data_callbacks.fetch_add(1, Ordering::Relaxed);
        let off = addr.checked_sub(self.base).ok_or(MemFault)? as usize;
        let slice = self.bytes.get(off..off + len).ok_or(MemFault)?;
        self.note_access(off, len);
        Ok(slice)
    }
    fn slice_mut(&mut self, addr: u32, len: usize) -> Result<&mut [u8], MemFault> {
        self.stats.data_callbacks.fetch_add(1, Ordering::Relaxed);
        let off = addr.checked_sub(self.base).ok_or(MemFault)? as usize;
        self.note_access(off, len);
        let slice = self.bytes.get_mut(off..off + len).ok_or(MemFault)?;
        if touches_code_page(self.code_pages, self.base, addr, len)
            && self.fetched.overlaps(addr, len)
        {
            self.code_dirty.record(addr, len);
        }
        Ok(slice)
    }
    /// One exclusive store, as a single atomic compare-and-swap
    /// where the address is naturally aligned: under SMP another
    /// core's store must not slip between the compare and the
    /// store and let two exclusive stores both succeed. The
    /// callback count and code-page record match the
    /// read-then-write this replaces - one callback, a second
    /// when it stores, a dirty range only for a store that landed
    /// on fetched code, applied at the resume boundary as before.
    fn write_exclusive<T: Copy + PartialEq>(
        &mut self,
        addr: u32,
        value: T,
        expected: T,
        cas: fn(&mut [u8], T, T) -> T,
    ) -> Result<bool, MemFault> {
        let len = size_of::<T>();
        self.stats.data_callbacks.fetch_add(1, Ordering::Relaxed);
        let off = addr.checked_sub(self.base).ok_or(MemFault)? as usize;
        if self.bytes.get(off..off + len).is_none() {
            return Err(MemFault);
        }
        self.note_access(off, len);
        if cas(&mut self.bytes[off..off + len], expected, value) != expected {
            return Ok(false);
        }
        self.stats.data_callbacks.fetch_add(1, Ordering::Relaxed);
        if touches_code_page(self.code_pages, self.base, addr, len)
            && self.fetched.overlaps(addr, len)
        {
            self.code_dirty.record(addr, len);
        }
        Ok(true)
    }
}

/// Host dispatch memory: `SliceMemory` plus the same code-page
/// write tracking guest stores get, so a service that patches code
/// (module load, JIT flush helpers, save-state restore) cannot
/// leave stale compiled blocks behind. Every other operation is
/// `SliceMemory`'s own, `direct` included: the bytes are in-process.
struct HostMem<'a> {
    inner: SliceMemory<'a>,
    base: u32,
    code_pages: &'a [AtomicU64],
    fetched: &'a FetchedCode,
    tracker: &'a DirtyTracker,
    stamp_map: Option<&'a Arc<dyn StampMap + Send + Sync>>,
    protect: &'a dyn Fn(usize, usize),
    dirty: DirtyRanges,
}

impl<'a> HostMem<'a> {
    fn new(
        bytes: &'a mut [u8], base: u32, code_pages: &'a [AtomicU64],
        fetched: &'a FetchedCode,
        tracker: &'a DirtyTracker,
        stamp_map: Option<&'a Arc<dyn StampMap + Send + Sync>>,
        protect: &'a dyn Fn(usize, usize),
    ) -> Self {
        Self {
            inner: SliceMemory(bytes),
            base,
            code_pages,
            fetched,
            tracker,
            stamp_map,
            protect,
            dirty: DirtyRanges::default(),
        }
    }
}

impl RuntimeMemory for HostMem<'_> {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn direct(&self) -> bool {
        self.inner.direct()
    }
    fn read(&self, off: usize, buf: &mut [u8]) {
        self.inner.read(off, buf);
    }
    fn write(&mut self, off: usize, bytes: &[u8]) {
        // Stamp discipline per armed page: see
        // `DirtyTracker::write_stamped_ranges`. Bytes first on
        // an armed page would let a proof scan clean over
        // bytes that had already changed.
        let inner = &mut self.inner;
        self.tracker
            .write_stamped(off, bytes.len(), || inner.write(off, bytes));
        if let Some(addr) = (off as u64)
            .checked_add(self.base as u64)
            .and_then(|a| u32::try_from(a).ok())
            && touches_code_page(self.code_pages, self.base, addr, bytes.len())
            && self.fetched.overlaps(addr, bytes.len())
        {
            self.dirty.record(addr, bytes.len());
        }
    }
    fn stamp_authored_range(&self, off: usize, len: usize) {
        self.tracker.stamp_authored_range(off, len);
    }
    fn write_authored(&mut self, off: usize, bytes: &[u8]) {
        // No stamp: the caller stamped the armed pages at
        // the pre-bump epoch, then armed and recorded before
        // the write (see `GuestMemory::write_authored`).
        self.inner.write(off, bytes);
        if let Some(addr) = (off as u64)
            .checked_add(self.base as u64)
            .and_then(|a| u32::try_from(a).ok())
            && touches_code_page(self.code_pages, self.base, addr, bytes.len())
            && self.fetched.overlaps(addr, bytes.len())
        {
            self.dirty.record(addr, bytes.len());
        }
    }
    fn cas_u32(&mut self, off: usize, expect: u32, new: u32) -> u32 {
        // The stamp lands before the swap whether or not it
        // stores: peeking first to stamp only on a likely store
        // would race a guest core writing `expect` in between,
        // and that store would land unstamped. A stamp over a
        // swap that did not store only costs a re-read.
        let inner = &mut self.inner;
        let cur = self
            .tracker
            .write_stamped(off, 4, || inner.cas_u32(off, expect, new));
        if cur == expect
            && let Some(addr) = (off as u64)
                .checked_add(self.base as u64)
                .and_then(|a| u32::try_from(a).ok())
            && touches_code_page(self.code_pages, self.base, addr, 4)
            && self.fetched.overlaps(addr, 4)
        {
            self.dirty.record(addr, 4);
        }
        cur
    }
    fn load_u32_seqcst(&self, off: usize) -> u32 {
        self.inner.load_u32_seqcst(off)
    }
    fn store_u32_seqcst(&mut self, off: usize, v: u32) {
        // Stamp discipline as `write` has it.
        let inner = &mut self.inner;
        self.tracker
            .write_stamped(off, 4, || inner.store_u32_seqcst(off, v));
        if let Some(addr) = (off as u64)
            .checked_add(self.base as u64)
            .and_then(|a| u32::try_from(a).ok())
            && touches_code_page(self.code_pages, self.base, addr, 4)
            && self.fetched.overlaps(addr, 4)
        {
            self.dirty.record(addr, 4);
        }
    }
    fn borrow(&self, off: usize, len: usize) -> Option<&[u8]> {
        self.inner.borrow(off, len)
    }
    fn note_stack_range(&self, off: usize, len: usize) {
        self.tracker.note_stack_range(off, len);
    }
    fn dirty_since(&self, off: usize, len: usize, stamp: u8) -> Option<bool> {
        self.tracker.dirty_since(off, len, stamp)
    }
    fn dirty_runs_since(
        &self,
        off: usize,
        len: usize,
        stamp: u8,
        out: &mut Vec<(usize, usize)>,
    ) -> Option<()> {
        self.tracker.dirty_runs_since(off, len, stamp, out)
    }
    fn bump_dirty_epoch(&self) -> Option<(u8, bool)> {
        self.tracker.bump_epoch()
    }
    fn dirty_epoch(&self) -> Option<u8> {
        Some(self.tracker.epoch())
    }
    fn rebase_dirty_epoch(&self, floor: u8) -> Option<u8> {
        self.tracker.rebase_epoch(floor)
    }
    fn protect_range(&self, off: usize, len: usize) {
        (self.protect)(off, len);
    }
    fn stamp_map(&self) -> Option<Arc<dyn StampMap + Send + Sync>> {
        self.stamp_map.cloned()
    }
    fn stamp_activity_range(&self, off: usize, len: usize) -> StampActivity {
        self.tracker.activity_range(off, len)
    }
}

macro_rules! mem_impl {
    () => {
        fn read8(&mut self, a: u32) -> Result<u8, MemFault> {
            Ok(self.slice(a, 1)?[0])
        }
        fn read16(&mut self, a: u32) -> Result<u16, MemFault> {
            Ok(u16::from_le_bytes(self.slice(a, 2)?.try_into().unwrap()))
        }
        fn read32(&mut self, a: u32) -> Result<u32, MemFault> {
            Ok(u32::from_le_bytes(self.slice(a, 4)?.try_into().unwrap()))
        }
        fn read64(&mut self, a: u32) -> Result<u64, MemFault> {
            Ok(u64::from_le_bytes(self.slice(a, 8)?.try_into().unwrap()))
        }
        fn write8(&mut self, a: u32, v: u8) -> Result<(), MemFault> {
            self.slice_mut(a, 1)?[0] = v;
            Ok(())
        }
        fn write16(&mut self, a: u32, v: u16) -> Result<(), MemFault> {
            self.slice_mut(a, 2)?.copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn write32(&mut self, a: u32, v: u32) -> Result<(), MemFault> {
            self.slice_mut(a, 4)?.copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn write64(&mut self, a: u32, v: u64) -> Result<(), MemFault> {
            self.slice_mut(a, 8)?.copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn read_code32(&mut self, a: u32) -> Option<u32> {
            self.stats.code_fetches.fetch_add(1, Ordering::Relaxed);
            if let Some(off) = a.checked_sub(self.base).map(|o| o as usize)
                && let Some(word) = self.code_pages.get(off / CODE_PAGE_BYTES / 64)
            {
                let bit = 1u64 << (off / CODE_PAGE_BYTES % 64);
                if word.fetch_or(bit, Ordering::SeqCst) & bit == 0 {
                    // First fetch from this page: stores to it must
                    // record dirty ranges and stamp, so mark it
                    // protected and drop it from the page table
                    // before any block compiled from it runs.
                    // Already-compiled blocks reload the entry on
                    // every access and fall back from here on. The
                    // flag is set before the unmap and the code
                    // bit before both, which is the order a
                    // concurrent `note_access` remap rechecks
                    // against (see there): a code page always ends
                    // protected and unmapped, whoever raced it.
                    if let Some(flag) = self.dirty.protected.get(off / CODE_PAGE_BYTES) {
                        flag.store(true, Ordering::SeqCst);
                    }
                    if let Some(table) = self.page_table {
                        table.unmap(a);
                    }
                }
            }
            // Mark the fetched word exact, and count a
            // word fetched for the first time apart from
            // refetches: unique growth is new code, a
            // refetch storm over a flat unique count is
            // invalidation or eviction retranslation.
            {
                let key = a / CODE_PAGE_BYTES as u32;
                if self.fetched_page.as_ref().map(|(held, _)| *held) != Some(key) {
                    self.fetched_page = Some((key, self.fetched.page(a)));
                }
                if let Some((_, words)) = &self.fetched_page {
                    let slot = ((a % CODE_PAGE_BYTES as u32) / 4) as usize;
                    let bit = 1u64 << (slot % 64);
                    if words[slot / 64].fetch_or(bit, Ordering::Relaxed) & bit == 0 {
                        self.stats.unique_fetches.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            if a == RETURN_ADDR {
                return Some(TrapKind::Return.word());
            }
            let trap_at = |addr: u32| {
                if self.externs.contains_key(&addr) {
                    Some(TrapKind::Extern)
                } else if self.redirects.contains_key(&addr) {
                    Some(TrapKind::Redirect)
                } else {
                    None
                }
            };
            if let Some(kind) = trap_at(a) {
                return Some(kind.word());
            }
            // A stub at a+2 (2 mod 4): Thumb fetch aligns down to
            // `a` and decodes the high halfword, so synthesize that
            // half as a Thumb SVC and keep the real low halfword,
            // which preceding Thumb code may legitimately execute or
            // complete a Thumb-32 instruction with. Such a stub is
            // Thumb-entry only, as on hardware: an ARM branch to it
            // aligns the PC down to `a` and executes that word, so
            // ARM callers reach it by `blx`, never by `bl`. The
            // one casualty is an ARM word or Thumb-32 instruction
            // overlapping the stub entry, which no legitimate entry
            // can be. Construction rejects two stubs sharing one
            // aligned word, so this never fights an exact trap at
            // `a`. If the preceding halfword is outside guest memory
            // it reads as a Thumb UDF; only the stub half is real.
            if a.is_multiple_of(4)
                && let Some(kind) = trap_at(a.wrapping_add(2))
            {
                let low = self.read32(a).unwrap_or(0xDEFE) & 0xFFFF;
                return Some(low | ((0xDF00 | kind.thumb_imm()) << 16));
            }
            self.read32(a).ok()
        }
        fn write_exclusive8(&mut self, a: u32, v: u8, e: u8) -> Result<bool, MemFault> {
            self.write_exclusive(a, v, e, cas_u8_bytes)
        }
        fn write_exclusive16(&mut self, a: u32, v: u16, e: u16) -> Result<bool, MemFault> {
            self.write_exclusive(a, v, e, cas_u16_bytes)
        }
        fn write_exclusive32(&mut self, a: u32, v: u32, e: u32) -> Result<bool, MemFault> {
            self.write_exclusive(a, v, e, cas_u32_bytes)
        }
        fn write_exclusive64(&mut self, a: u32, v: u64, e: u64) -> Result<bool, MemFault> {
            self.write_exclusive(a, v, e, cas_u64_bytes)
        }
    };
}

impl GuestMemory for MemView<'_> {
    mem_impl!();
    fn bytes_mut(&mut self) -> Option<&mut [u8]> {
        Some(self.bytes)
    }
    fn code_written(&self) -> bool {
        !self.code_dirty.is_empty()
    }
}

/// The Dynarmic implementation of the scheduler engine seam.
/// Cloning shares the same guest memory, host and thread handles,
/// so a front-end can keep a handle for memory access and host
/// queries while the scheduler owns another clone.
pub struct DynarmicEngine<H> {
    shared: Arc<Shared<H>>,
}

impl<H> Clone for DynarmicEngine<H> {
    fn clone(&self) -> Self {
        Self {
            shared: self.shared.clone(),
        }
    }
}

impl<H> DynarmicEngine<H> {
    /// The shared host, for a scheduler/front-end that owns the run.
    pub fn host_handle(&self) -> Arc<Mutex<H>> {
        self.shared.host.clone()
    }

    /// Host-call dispatches so far, cumulative: a front-end
    /// differences it per frame to split guest time into
    /// guest execution and host calls.
    pub fn imports_total(&self) -> u64 {
        self.shared.import_count.load(Ordering::Relaxed)
    }

    /// Cumulative guest-execution counters, in the order
    /// the frame timing line names them: code fetches,
    /// unique fetched words, invalidation ranges by
    /// writer (guest, host, maintenance), data callbacks,
    /// invalidation ranges, invalidation bytes, whole
    /// cache clears, cache-maintenance exits, ISB exits,
    /// backend runs, thread spawns, fast imports, inline
    /// imports. Atomics only; no lock is taken.
    pub fn guest_stats(&self) -> [u64; 15] {
        let stats = &self.shared.stats;
        [
            stats.code_fetches.load(Ordering::Relaxed),
            stats.unique_fetches.load(Ordering::Relaxed),
            stats.inval_guest.load(Ordering::Relaxed),
            stats.inval_host.load(Ordering::Relaxed),
            stats.inval_maintenance.load(Ordering::Relaxed),
            stats.data_callbacks.load(Ordering::Relaxed),
            stats.invalidation_ranges.load(Ordering::Relaxed),
            stats.invalidation_bytes.load(Ordering::Relaxed),
            stats.cache_clears.load(Ordering::Relaxed),
            stats.maintenance_exits.load(Ordering::Relaxed),
            stats.isb_exits.load(Ordering::Relaxed),
            stats.run_exits.load(Ordering::Relaxed),
            self.shared.spawn_count.load(Ordering::Relaxed),
            stats.fast_imports.load(Ordering::Relaxed),
            stats.inline_imports.load(Ordering::Relaxed),
        ]
    }

    /// Arm inline import dispatch and redirect jumps on or off
    /// between resumes. The initial value is
    /// `VITARS_INLINE_IMPORTS` (on unless `=0`); off is an exit
    /// per import and redirect, the old path whole.
    pub fn set_inline_imports(&self, enabled: bool) {
        self.shared.inline_imports.store(enabled, Ordering::Relaxed);
    }

    /// `(guest base, bytes)` of the shared guest memory.
    pub fn guest_region(&self) -> (u32, usize) {
        (self.shared.base, self.shared.mem_len)
    }

    /// The dirty-stamp map as a lendable handle, paired with
    /// this engine's guest-region base: a worker proving
    /// texture sets from stamps alone takes this and the
    /// snapshot lock, and never waits on a resume. See
    /// `StampMap` in the core.
    pub fn stamp_handle(&self) -> StampHandle {
        StampHandle::new(self.shared.stamp_map.clone(), self.shared.base)
    }

    /// Guest memory as a lendable view for a resolver worker:
    /// the same bytes, stamps, protection and code invalidation
    /// the dispatch memory reaches, held over the shared pieces
    /// alone, so the view is `Send` and a worker holding the
    /// snapshot lock never waits on a guest resume or the host
    /// lock to read it. Lending the view attaches nothing: no
    /// worker is spawned and no job is routed to one here.
    pub fn resolver_memory(&self) -> ResolverMemory {
        ResolverMemory::new(self.shared.memory.clone())
    }

    fn offset(&self, addr: u32, len: usize) -> Option<usize> {
        let off = addr.checked_sub(self.shared.base)? as usize;
        (off.checked_add(len)? <= self.shared.mem_len).then_some(off)
    }

    /// Read `len` bytes of guest memory at `addr`. Returns an empty
    /// vec if the range is out of bounds.
    pub fn read_guest(&self, addr: u32, len: usize) -> Vec<u8> {
        let Some(off) = self.offset(addr, len) else {
            return Vec::new();
        };
        let mut out = vec![0u8; len];
        self.shared.mem.read_into(off, &mut out);
        out
    }

    /// Bulk-read guest memory into `buf`; false (leaving `buf`
    /// untouched) if the range is out of bounds.
    pub fn read_guest_into(&self, addr: u32, buf: &mut [u8]) -> bool {
        let Some(off) = self.offset(addr, buf.len()) else {
            return false;
        };
        self.shared.mem.read_into(off, buf);
        true
    }

    /// Write guest memory at `addr`; out-of-range writes are
    /// dropped. Compiled code covering the range is invalidated.
    pub fn write_guest(&self, addr: u32, bytes: &[u8]) {
        let Some(off) = self.offset(addr, bytes.len()) else {
            return;
        };
        self.shared.dirty.write_stamped(off, bytes.len(), || {
            self.shared.mem.view_mut()[off..off + bytes.len()].copy_from_slice(bytes)
        });
        self.shared.invalidate_range(addr, bytes.len(), InvalWriter::Host);
    }

    /// SeqCst load of the word at `addr` (zero out of range):
    /// the deferred settle's reads beside parallel fast
    /// forms. The atomic form, never a plain copy, so the
    /// load orders against their SeqCst stores and swaps.
    pub fn word_seqcst(&self, addr: u32) -> u32 {
        let Some(off) = self.offset(addr, 4) else {
            return 0;
        };
        load_u32_bytes(&self.shared.mem.view_mut()[off..off + 4])
    }

    /// SeqCst store of `value` at `addr` (dropped out of
    /// range), stamped before the store and invalidating
    /// compiled code over it, as [`write_guest`](Self::write_guest).
    pub fn set_word_seqcst(&self, addr: u32, value: u32) {
        let Some(off) = self.offset(addr, 4) else {
            return;
        };
        self.shared.dirty.write_stamped(off, 4, || {
            store_u32_bytes(&mut self.shared.mem.view_mut()[off..off + 4], value)
        });
        self.shared.invalidate_range(addr, 4, InvalWriter::Host);
    }

    /// Store `new` at `addr` if it reads `expect`; return
    /// what it read (zero out of range, storing nothing).
    /// On an armed page it stamps before the swap whether or
    /// not it stores, as the dispatch memory's CAS does.
    pub fn cas_word(&self, addr: u32, expect: u32, new: u32) -> u32 {
        let Some(off) = self.offset(addr, 4) else {
            return 0;
        };
        let cur = self.shared.dirty.write_stamped(off, 4, || {
            cas_u32_bytes(&mut self.shared.mem.view_mut()[off..off + 4], expect, new)
        });
        if cur == expect {
            self.shared.invalidate_range(addr, 4, InvalWriter::Host);
        }
        cur
    }

    /// Guest word at `addr`, or `None` when out of bounds. Never
    /// blocks and never waits for a resume: the memory is shared,
    /// so a watchdog on another host thread samples the live word
    /// while a guest thread is stalled inside `resume`. A plain
    /// load, so a racing guest store may tear it; the SeqCst form
    /// is [`word_seqcst`](Self::word_seqcst).
    pub fn try_read_word(&self, addr: u32) -> Option<u32> {
        let off = self.offset(addr, 4)?;
        let mut bytes = [0u8; 4];
        self.shared.mem.read_into(off, &mut bytes);
        Some(u32::from_le_bytes(bytes))
    }
}

/// Whether trivial imports are answered in the engine, without the
/// host lock (`VITARS_FAST_IMPORTS=0` is the arm back to dispatching
/// every import through the host). Read once at engine construction,
/// so set it before the run starts.
fn fast_imports_enabled() -> bool {
    vitars_core::knobs::flag_or("VITARS_FAST_IMPORTS", true)
}

/// Whether Continue imports dispatch and redirects jump inside
/// the SVC callback, without a JIT exit per import or redirect
/// (`VITARS_INLINE_IMPORTS=0` is the arm back to exiting on
/// every import and redirect). Read once at engine
/// construction, so set it before the run starts.
fn inline_imports_enabled() -> bool {
    vitars_core::knobs::flag_or("VITARS_INLINE_IMPORTS", true)
}

impl<H: ImportDispatch> DynarmicEngine<H> {
    /// Stand up shared guest memory seeded with `code` at `base`.
    /// `externs` maps import stub address to dense import index;
    /// `redirects` maps stub address to `(guest target, thumb)`.
    /// Stubs trap on fetch (see the module docs); guest memory is
    /// never patched, so a stub need not lie inside guest memory
    /// and the bytes at and after it stay the image's own. A stub
    /// or target address may carry the Thumb bit; it is normalized
    /// away (for a target it also sets `thumb`). Identical
    /// duplicate externs/redirects are deduplicated; conflicting
    /// ones are rejected: same stub with a different index/target,
    /// a stub that is both extern and redirect, two stubs sharing
    /// one aligned word (2 bytes apart, where no single fetch word
    /// can trap both in both modes), or a stub inside the return
    /// sentinel's word. Import indices have no width limit.
    /// `import_nids` is the `(library_nid, func_nid)` pair per dense
    /// import index (the linker's `imports`); it only builds the
    /// fast-import table, and an empty slice disables that table.
    /// `thumb_entries` says every thread entry (spawn, main, entry
    /// sequence) starts in Thumb state even when its address is even:
    /// the retail linker and host strip the Thumb bit from entry
    /// addresses, so the bit cannot be recovered from the address.
    /// Guest-call and EXIT-handler entries keep their own Thumb bit
    /// either way. `host` is the same shared host the scheduler
    /// holds.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        code: &[u8],
        base: u32,
        mem_bytes: u32,
        externs: &[(u32, u32)],
        redirects: &[(u32, u32, bool)],
        import_nids: &[(u32, u32)],
        thumb_entries: bool,
        host: Arc<Mutex<H>>,
        quantum_ticks: u64,
        code_cache_size: usize,
        max_threads: usize,
    ) -> Option<Self> {
        if (mem_bytes as usize) < code.len() || quantum_ticks == 0 {
            return None;
        }
        // Reject ambiguous traps before standing anything up.
        let mut extern_map: TrapMap<u32> = TrapMap::default();
        for &(addr, index) in externs {
            let addr = addr & !1;
            match extern_map.get(&addr) {
                Some(&existing) if existing != index => return None,
                Some(_) => {}
                None => {
                    extern_map.insert(addr, index);
                }
            }
        }
        let mut redirect_map: TrapMap<(u32, bool)> = TrapMap::default();
        for &(addr, target, thumb) in redirects {
            let addr = addr & !1;
            let target = (target & !1, thumb || target & 1 != 0);
            match redirect_map.get(&addr) {
                Some(&existing) if existing != target => return None,
                Some(_) => {}
                None => {
                    redirect_map.insert(addr, target);
                }
            }
        }
        // One trap per aligned word, and none in the return
        // sentinel's word: a fetch word can carry only one stub's
        // dual-mode SVC (see `read_code32`).
        let mut trap_words: HashMap<u32, u32> = HashMap::new();
        for &stub in extern_map.keys().chain(redirect_map.keys()) {
            if stub & !3 == RETURN_ADDR {
                return None;
            }
            match trap_words.get(&(stub & !3)) {
                Some(&existing) if existing != stub => return None,
                Some(_) => return None, // extern and redirect share a stub
                None => {
                    trap_words.insert(stub & !3, stub);
                }
            }
        }
        let monitor = Monitor::new(max_threads)?;
        let mem = SharedGuestMem::seeded(mem_bytes as usize, code);
        let code_page_words = mem.len().div_ceil(CODE_PAGE_BYTES).div_ceil(64);
        // Page table over whole guest pages only: a partial last
        // page stays null so accesses past the region fault in the
        // callbacks instead of touching host heap, and pages past
        // the 32-bit wrap are never mapped. `mem` is never resized
        // after this, so the mapped pointers stay valid for the
        // engine's lifetime; backends hold an `Arc` clone of the
        // table and are dropped before the region.
        let page_table = if (base as usize).is_multiple_of(PAGE_TABLE_PAGE_BYTES) {
            let table = PageTable::new();
            let whole_pages = (mem.len() / PAGE_TABLE_PAGE_BYTES)
                .min(((1u64 << 32) - base as u64) as usize / PAGE_TABLE_PAGE_BYTES);
            let mem_ptr = mem.ptr();
            for page in 0..whole_pages {
                let guest = base + (page * PAGE_TABLE_PAGE_BYTES) as u32;
                // SAFETY: page is a whole page inside `mem`, which
                // outlives every backend (see above).
                unsafe {
                    table.map(guest, mem_ptr.add(page * PAGE_TABLE_PAGE_BYTES));
                }
            }
            Some(table)
        } else {
            None
        };
        let fast_table: Vec<Option<FastImport>> = if fast_imports_enabled() {
            import_nids
                .iter()
                .map(|&(_, func_nid)| fast_imports::fast_import(func_nid))
                .collect()
        } else {
            Vec::new()
        };
        let fast_count = fast_table.iter().filter(|spec| spec.is_some()).count();
        if fast_count > 0 {
            tracing::info!(
                target: "vitars::status",
                "dynarmic: {fast_count} of {} imports take the fast path",
                import_nids.len()
            );
        }
        let dirty = Arc::new(DirtyTracker::new(mem.len()));
        let stamp_map: Arc<dyn StampMap + Send + Sync> =
            Arc::new(EngineStampMap(dirty.clone()));
        Some(Self {
            shared: Arc::new(Shared {
                host,
                externs: extern_map,
                redirects: redirect_map,
                fast_imports: fast_table,
                inline_imports: AtomicBool::new(inline_imports_enabled()),
                thumb_entries,
                backend_pool: Mutex::new(Vec::new()),
                monitor,
                quantum_ticks,
                code_cache_size,
                spawn_count: AtomicU64::new(0),
                import_count: AtomicU64::new(0),
                first_run_logged: AtomicBool::new(false),
                first_exit_logged: AtomicBool::new(false),
                fast_globals: FastGlobals::default(),
                memory: SharedMemory {
                    base,
                    mem_len: mem.len(),
                    code_pages: (0..code_page_words)
                        .map(|_| AtomicU64::new(0))
                        .collect::<Vec<_>>()
                        .into(),
                    fetched: Arc::new(FetchedCode::default()),
                    page_table,
                    dirty,
                    stamp_map,
                    handles: Arc::new(Mutex::new(Vec::new())),
                    stats: Arc::new(GuestStats::default()),
                    mem: Arc::new(mem),
                },
            }),
        })
    }

    /// Convenience constructor with default quantum and code cache.
    /// Entries keep their own Thumb bit (`thumb_entries` is false).
    pub fn with_defaults(
        code: &[u8],
        base: u32,
        mem_bytes: u32,
        externs: &[(u32, u32)],
        redirects: &[(u32, u32, bool)],
        host: Arc<Mutex<H>>,
    ) -> Option<Self> {
        Self::new(
            code,
            base,
            mem_bytes,
            externs,
            redirects,
            &[],
            false,
            host,
            DEFAULT_QUANTUM_TICKS,
            DEFAULT_CODE_CACHE,
            256,
        )
    }

    /// Spawn the main thread at `entry` (Thumb bit preserved, or
    /// forced Thumb by `thumb_entries`).
    pub fn spawn_main(
        &self,
        entry: u32,
        stack_top: u32,
        thid: i32,
        priority: i32,
    ) -> Option<DynarmicThread<H>> {
        self.spawn_seq(&[entry], [0; 4], stack_top, thid, priority)
    }

    /// Spawn the main thread running `entries` in sequence on one
    /// thread: every `module_start` in load order, then the eboot
    /// entry last. TLS is allocated and seeded once, before the
    /// first entry. Only the last entry receives `args` in r0..r3;
    /// earlier entries start with r0..r3 zeroed, as a loader calls
    /// `module_start(0, NULL)`. Each entry starts on a fresh stack
    /// (`stack_top`) but otherwise preserves the register file, VFP
    /// state and thread pointers the previous entry left. The host
    /// is told `thread_entry_starting(thid, false)` for each
    /// intermediate entry and `true` for the last, so EXIT event
    /// handlers are owed only when the last entry ends. An
    /// intermediate entry that returns, or ends itself with
    /// `SvcOutcome::ThreadExit`, advances to the next entry;
    /// `Halt`/`Fatal` finish the thread. Empty `entries` is
    /// rejected.
    pub fn spawn_main_seq(
        &self,
        entries: &[u32],
        args: [u32; 4],
        stack_top: u32,
        thid: i32,
        priority: i32,
    ) -> Option<DynarmicThread<H>> {
        self.spawn_seq(entries, args, stack_top, thid, priority)
    }

    fn spawn_seq(
        &self,
        entries: &[u32],
        args: [u32; 4],
        stack_top: u32,
        thid: i32,
        priority: i32,
    ) -> Option<DynarmicThread<H>> {
        let (&first, rest) = entries.split_first()?;
        let last = rest.is_empty();
        let pooled = self
            .shared
            .backend_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop();
        let reused = pooled.is_some();
        let mut backend = match pooled {
            Some(b) => b,
            None => DynarmicBackend::new(
                &self.shared.monitor,
                self.shared.code_cache_size,
                self.shared.page_table.clone(),
            )?,
        };
        let mut state = CpuState::default();
        state.regs[..4].copy_from_slice(if last { &args } else { &[0; 4] });
        state.regs[13] = stack_top;
        state.regs[14] = RETURN_ADDR; // dual-mode trap: any return form lands here
        state.regs[15] = first & !1;
        if self.shared.thumb_entries || first & 1 != 0 {
            state.cpsr |= 1 << 5;
        }
        // Reset before asking the host for TLS: that call marks the
        // block seeded on first handout, so failing construction
        // after it would leave a fallback engine an unseeded block.
        // TPIDRURO is filled in below; `run` syncs state to the JIT.
        if !(if reused {
            backend.reset_keep_cache(state)
        } else {
            backend.reset(state)
        }) {
            return None;
        }
        // TLS: host allocates the block once for the whole sequence
        // and may hand back an init image to copy into its head.
        let (tls_base, init_src, init_len) = {
            let mut host = self.shared.host.lock().unwrap_or_else(|e| e.into_inner());
            host.set_current_thread(thid);
            host.thread_tls_base(thid)
        };
        // One thread pointer behind both CP15 spellings (see the
        // shim): seed both state fields so no path can observe a
        // split register.
        backend.state_mut().tpidruro = tls_base;
        backend.state_mut().tpidrurw = tls_base;
        if init_len > 0 && tls_base != 0 {
            let base = self.shared.base;
            let src = init_src.wrapping_sub(base) as usize;
            let dst = tls_base.wrapping_sub(base) as usize;
            let len = init_len as usize;
            if src
                .checked_add(len)
                .is_some_and(|end| end <= self.shared.mem.len())
                && dst
                    .checked_add(len)
                    .is_some_and(|end| end <= self.shared.mem.len())
            {
                self.shared
                    .dirty
                    .write_stamped(dst, len, || self.shared.mem.copy_within(src, dst, len));
                // Host write like any other: no thread may keep
                // compiled blocks over the copied bytes.
                self.shared.invalidate_range(tls_base, len, InvalWriter::Host);
            }
        }
        {
            let mut handles = self
                .shared
                .handles
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            handles.retain(|h| h.is_alive());
            let handle = backend.handle();
            if !handles.iter().any(|h| h.same(&handle)) {
                handles.push(handle);
            }
        }
        {
            let mut host = self.shared.host.lock().unwrap_or_else(|e| e.into_inner());
            host.set_current_thread(thid);
            host.thread_entry_starting(thid, last);
            // Seed the published globals before the guest runs,
            // so its first fast form need not cross to learn
            // them (see `FastGlobals::seed`).
            self.shared.fast_globals.seed(&*host);
        }
        let spawns = self.shared.spawn_count.fetch_add(1, Ordering::Relaxed) + 1;
        if spawns <= BREADCRUMB_LIMIT || (spawns <= 1024 && spawns.is_power_of_two()) {
            tracing::info!(
                target: "vitars::status",
                "dynarmic: guest thread spawn #{spawns} thid={thid} entry={first:#x} entries={} sp={stack_top:#x}",
                entries.len()
            );
        }
        let stop = {
            let handle = backend.handle();
            Arc::new(move || handle.halt_external()) as StopHandle
        };
        Some(DynarmicThread {
            backend: Some(backend),
            shared: self.shared.clone(),
            thid,
            priority,
            frames: Vec::new(),
            finished: false,
            pending_resume_code: false,
            return_code: None,
            // Remaining entries, reversed so `pop` takes the next.
            pending_entries: rest.iter().rev().copied().collect(),
            seq_args: args,
            stack_top,
            seeded_tp: tls_base,
            tp_change_logged: false,
            last_import: None,
            thread_id_cache: None,
            tls_base_cache: None,
            stop,
        })
    }
}

impl<H: ImportDispatch> GuestEngine for DynarmicEngine<H> {
    type Thread = DynarmicThread<H>;

    fn spawn(&mut self, reentry: &Reentry) -> Result<DynarmicThread<H>, ()> {
        self.spawn_seq(
            &[reentry.entry],
            [reentry.arg_len, reentry.arg_ptr, reentry.r2, reentry.r3],
            reentry.stack_top,
            reentry.thid,
            reentry.priority,
        )
        .ok_or(())
    }

    fn write_mem(&mut self, addr: u32, bytes: &[u8]) {
        self.write_guest(addr, bytes);
    }

    fn read_mem(&self, addr: u32, out: &mut [u8]) -> bool {
        self.read_guest_into(addr, out)
    }
    fn word_seqcst(&self, addr: u32) -> u32 {
        DynarmicEngine::word_seqcst(self, addr)
    }
    fn set_word_seqcst(&mut self, addr: u32, value: u32) {
        DynarmicEngine::set_word_seqcst(self, addr, value);
    }
    fn cas_word(&mut self, addr: u32, expect: u32, new: u32) -> u32 {
        DynarmicEngine::cas_word(self, addr, expect, new)
    }
    // mirror_base stays None: inline imports are a transpiler
    // emission; Dynarmic executes the real stubs.
}

/// One guest thread on Dynarmic. A CallGuest frame stack replaces
/// the Wasm fiber stack: each nested guest call saves the full CPU
/// state and re-dispatches its import on return.
pub struct DynarmicThread<H> {
    backend: Option<DynarmicBackend>,
    shared: Arc<Shared<H>>,
    thid: i32,
    priority: i32,
    frames: Vec<CallFrame>,
    finished: bool,
    pending_resume_code: bool,
    return_code: Option<u32>,
    /// Entry-sequence entries not yet started, reversed so `pop`
    /// takes the next. Empty outside a sequence's intermediate
    /// entries (and for ordinary spawned threads).
    pending_entries: Vec<u32>,
    /// Launch arguments, handed to the sequence's last entry only.
    seq_args: [u32; 4],
    /// Fresh stack top each sequence entry (and EXIT handler)
    /// starts from.
    stack_top: u32,
    /// Thread pointer the host seeded at spawn. A guest write to
    /// TPIDRURW/TPIDRURO moves it; the first move is logged once so
    /// a run shows whether the title manages its own TLS pointer.
    seeded_tp: u32,
    tp_change_logged: bool,
    /// Last import dispatched on this thread, `(index, lr)`, named
    /// in a fault report so the death can be tied to a service.
    last_import: Option<(u32, u32)>,
    /// The id `sceKernelGetThreadId` last reported on this thread,
    /// for its fast form. Retained across host dispatches that
    /// continue this thread, dropped at every resume boundary and
    /// after every non-Continue outcome: a call that moves the
    /// fiber mapping behind the answer blocks the caller, so the
    /// mapping can only observably change at those points (see
    /// `FastImport::ThreadId`).
    thread_id_cache: Option<u32>,
    /// The TLS slot-array base a host `sceKernelGetTLSAddr`
    /// answer implied on this thread, for its fast form.
    /// Retained and dropped exactly as the thread id is: both
    /// answers are keyed by the logical thread, so they can
    /// only observably change at the same points (see
    /// `FastImport::TlsAddr`).
    tls_base_cache: Option<u32>,
    /// This backend's external-halt handle, built once at spawn so
    /// taking it per parallel dispatch is an `Arc` clone, not an
    /// allocation. It names the backend this thread was spawned
    /// with; the coordinator only calls it for a resume in flight,
    /// before any release could pool that backend for another
    /// thread.
    stop: StopHandle,
}

struct CallFrame {
    saved: CpuState,
    /// Import to re-dispatch, or `None` for EXIT handlers. An
    /// option, not a sentinel index, so every u32 import index is
    /// a real one.
    redispatch: Option<u32>,
    /// Seeded state for EXIT handler frames.
    entry_state: Option<CpuState>,
}

impl<H> Shared<H> {
    fn pool_backend(&self, backend: DynarmicBackend) {
        let mut pool = self.backend_pool.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < 8 {
            pool.push(backend);
        }
    }
}

impl<H> Drop for DynarmicThread<H> {
    fn drop(&mut self) {
        if let Some(backend) = self.backend.take() {
            self.shared.pool_backend(backend);
        }
    }
}

impl<H> ThreadHandle for DynarmicThread<H> {
    fn thid(&self) -> i32 {
        self.thid
    }
    fn priority(&self) -> i32 {
        self.priority
    }
    fn release(&mut self) {
        if let Some(backend) = self.backend.take() {
            self.shared.pool_backend(backend);
        }
        self.frames.clear();
        self.pending_entries.clear();
    }
    fn discard(&mut self) {
        // A panicked resume may have left the backend mid-run:
        // drop it whole instead of pooling it for the next
        // thread. `Drop` would pool a backend still held, so
        // take it out first.
        drop(self.backend.take());
        self.frames.clear();
        self.pending_entries.clear();
    }
    fn fuel_used(&mut self) -> Option<u64> {
        self.backend.as_ref().map(|b| b.ticks_used_total())
    }
    fn arm_retired(&mut self) -> Option<u64> {
        self.backend.as_ref().map(|b| b.ticks_used_total())
    }
    fn stop_handle(&self) -> Option<StopHandle> {
        // The backend's external halt: atomic in Dynarmic, safe
        // while the resume runs on a worker. The resume surfaces it
        // as `Exit::External`, clears it, and suspends as a quantum
        // stop, so the thread re-picks exactly as a preemption
        // would leave it. A halt landing after the resume finished
        // stops the next resume at once instead (see `StopHandle`).
        self.backend.as_ref().map(|_| self.stop.clone())
    }
}

/// Return from an import stub through lr, as `bx lr` would:
/// pc and the Thumb bit from lr, everything else (IT state
/// included) exactly as the SVC left it.
fn return_to_caller_state(regs: &mut [u32; 16], cpsr: &mut u32) {
    let lr = regs[14];
    regs[15] = lr & !1;
    if lr & 1 != 0 {
        *cpsr |= 1 << 5;
    } else {
        *cpsr &= !(1 << 5);
    }
}

/// Jump to a redirect target as a plain branch would: pc and the
/// Thumb bit change, IT predication does not leak into the callee,
/// and every other register (lr, r12, arguments, flags) is the
/// caller's own.
fn jump_to_redirect_state(regs: &mut [u32; 16], cpsr: &mut u32, target: u32, thumb: bool) {
    regs[15] = target;
    *cpsr &= !CPSR_IT_MASK;
    if thumb {
        *cpsr |= 1 << 5;
    } else {
        *cpsr &= !(1 << 5);
    }
}

/// The thread fields one import dispatch touches, borrowed
/// apart from the backend: the inline SVC handler dispatches
/// while the backend is mid-run, so dispatch takes the guest
/// state directly instead of reading it back from the backend.
struct ImportDispatcher<'a, H> {
    shared: &'a Shared<H>,
    thid: i32,
    seeded_tp: u32,
    tp_change_logged: &'a mut bool,
    last_import: &'a mut Option<(u32, u32)>,
    thread_id_cache: &'a mut Option<u32>,
    tls_base_cache: &'a mut Option<u32>,
}

/// The thread-id cache after one host-path dispatch: a thread-id
/// answer that continues refreshes it, any other Continue retains
/// it, and every non-Continue outcome drops it. See the cache
/// field for the fiber-mapping invariant this rests on.
fn thread_id_cache_after(
    cache: Option<u32>,
    spec: Option<FastImport>,
    outcome: &SvcOutcome,
    ret: u32,
) -> Option<u32> {
    match outcome {
        SvcOutcome::Continue if spec == Some(FastImport::ThreadId) => Some(ret),
        SvcOutcome::Continue => cache,
        _ => None,
    }
}

/// The TLS slot-array base cache after one host-path dispatch:
/// a valid key's nonzero `sceKernelGetTLSAddr` answer that
/// continues fills it (the answer minus the key's offset), any
/// other Continue retains it, and every non-Continue outcome
/// drops it. A null answer - an invalid key, or the allocation
/// failing - never fills it, so that call retries on the host.
fn tls_base_cache_after(
    cache: Option<u32>,
    spec: Option<FastImport>,
    outcome: &SvcOutcome,
    key: u32,
    ret: u32,
) -> Option<u32> {
    match outcome {
        SvcOutcome::Continue if spec == Some(FastImport::TlsAddr) => {
            match ret.checked_sub(key.wrapping_mul(4)) {
                Some(base) if base != 0 && key <= vitars_core::host_calls::TLS_KEY_MAX => {
                    Some(base)
                }
                _ => cache,
            }
        }
        SvcOutcome::Continue => cache,
        _ => None,
    }
}

impl<H: ImportDispatch> ImportDispatcher<'_, H> {
    fn dispatch(
        &mut self,
        index: u32,
        state: &mut SvcState,
        mem_bytes: &mut [u8],
    ) -> Result<SvcOutcome, FiberEnd> {
        // In place: the state's register files are the host
        // seam's own shapes, so no copy stands either side.
        // The TLS key, before a host answer overwrites r0.
        let key = state.regs[0];
        *self.last_import = Some((index, state.regs[14]));
        let tp = state.tpidruro;
        if tp != self.seeded_tp && !*self.tp_change_logged {
            *self.tp_change_logged = true;
            tracing::info!(
                target: "vitars::status",
                "dynarmic: guest moved thread pointer thid={} {:#x} -> {:#x} pc={:#x} lr={:#x}",
                self.thid,
                self.seeded_tp,
                tp,
                state.regs[15],
                state.regs[14]
            );
        }
        // Before dispatch, so the breadcrumb survives a death inside
        // the host call. The seam carries only the dense index; the
        // import name lives in the host's dispatch table.
        let imports = self.shared.import_count.fetch_add(1, Ordering::Relaxed) + 1;
        if imports <= BREADCRUMB_LIMIT || (imports <= 65_536 && imports.is_multiple_of(4096)) {
            tracing::info!(
                target: "vitars::status",
                "dynarmic: import dispatch #{imports} index={index} thid={} pc={:#x} lr={:#x} r0={:#x}",
                self.thid,
                state.regs[15],
                state.regs[14],
                state.regs[0]
            );
        }
        // The fast path: a trivial import answered here, before the
        // host lock, with the handler's exact stores and return (see
        // `vitars_core::vita::fast_imports` for the contract and what
        // it deliberately does not reproduce). A plan that would land
        // a store on a code page falls back whole, before any store,
        // so compiled-code invalidation stays the host path's job.
        let spec = self
            .shared
            .fast_imports
            .get(index as usize)
            .copied()
            .flatten();
        // Only a fast form reads the globals; a host-only
        // import pays no snapshot loads for them.
        let globals = spec.map(|_| self.shared.fast_globals.snapshot());
        if let Some(spec) = spec
            && let Some(globals) = globals
            && let Some(plan) = fast_imports::plan(
                spec,
                &state.regs,
                &state.ext_regs,
                mem_bytes,
                self.shared.base,
                *self.thread_id_cache,
                *self.tls_base_cache,
                globals.0,
                globals.1,
                globals.2,
                globals.3,
                self.thid,
            )
            && !plan.writes[..plan.write_count].iter().any(|&(addr, _)| {
                fast_imports::store_offset(addr, self.shared.base, mem_bytes.len()).is_some()
                    && touches_code_page(&self.shared.code_pages, self.shared.base, addr, 4)
            })
            && !plan.copies[..plan.copy_count].iter().any(|copy| {
                touches_code_page(
                    &self.shared.code_pages,
                    self.shared.base,
                    copy.dst,
                    copy.len as usize,
                )
            })
            // The CAS destinations are stores too: a swap
            // landing on a code page falls back whole.
            && ![plan.cas, plan.cas_after].into_iter().flatten().any(|cas| {
                fast_imports::store_offset(cas.addr, self.shared.base, mem_bytes.len()).is_some()
                    && touches_code_page(&self.shared.code_pages, self.shared.base, cas.addr, 4)
            })
        {
            // The plan's destination ranges, for the stamp
            // discipline a host write has (see
            // `DirtyTracker::write_stamped_ranges`): one
            // registered landing stamping before the bytes
            // where a page is armed, and no landing at all
            // where none is. `apply`'s own stamp calls are
            // then the no-op they document for a caller that
            // stamped the destinations itself. A plan landing
            // no bytes has no ranges and registers nothing.
            let mut ranges = [(0usize, 0usize); 13];
            let mut range_count = 0usize;
            let mut push_range = |off: Option<usize>, len: usize| {
                if let Some(off) = off
                    && len > 0
                {
                    ranges[range_count] = (off, len);
                    range_count += 1;
                }
            };
            for cas in [plan.cas, plan.cas_after].into_iter().flatten() {
                push_range(
                    fast_imports::store_offset(cas.addr, self.shared.base, mem_bytes.len()),
                    4,
                );
            }
            for copy in &plan.copies[..plan.copy_count] {
                let len = copy.len as usize;
                let off = copy
                    .dst
                    .checked_sub(self.shared.base)
                    .map(|off| off as usize)
                    .filter(|off| off.checked_add(len).is_some_and(|end| end <= mem_bytes.len()));
                push_range(off, len);
            }
            for &(addr, _) in &plan.writes[..plan.write_count] {
                push_range(
                    fast_imports::store_offset(addr, self.shared.base, mem_bytes.len()),
                    4,
                );
            }
            if let Some(recheck) = plan.recheck {
                push_range(
                    fast_imports::store_offset(recheck.count, self.shared.base, mem_bytes.len()),
                    4,
                );
            }
            let executed = self
                .shared
                .dirty
                .write_stamped_ranges(&ranges[..range_count], || {
                    fast_imports::apply(&plan, mem_bytes, self.shared.base, &mut |_, _| {})
                });
            // A lost CAS lands nothing: fall through to the
            // host handler whole, registers untouched, and it
            // re-decides from the words as they now stand.
            if let Some(ret) = executed {
                state.regs[0] = ret;
                if let Some(hi) = plan.ret_hi {
                    state.regs[1] = hi;
                }
                if let Some((r2, r3)) = plan.ret_r2_r3 {
                    state.regs[2] = r2;
                    state.regs[3] = r3;
                }
                self.shared
                    .stats
                    .fast_imports
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(SvcOutcome::Continue);
            }
        }
        let outcome = {
            let mut host = self.shared.host.lock().unwrap_or_else(|e| e.into_inner());
            host.set_current_thread(self.thid);
            let protect = |off: usize, len: usize| self.shared.protect_range(off, len);
            let mut slice = HostMem::new(
                mem_bytes, self.shared.base, &self.shared.code_pages,
                &self.shared.fetched, &self.shared.dirty,
                Some(&self.shared.stamp_map), &protect,
            );
            let outcome =
                host.dispatch(index, &mut state.regs, &mut state.ext_regs, &mut slice, self.shared.base);
            // Publish the globals this dispatch may have moved,
            // for every thread's fast forms (see `FastGlobals`).
            self.shared.fast_globals.publish(&*host);
            // Before the guest runs again: blocks covering anything
            // the service wrote into a code page are stale.
            self.shared.invalidate_dirty(slice.dirty, InvalWriter::Host);
            outcome
        };
        // A host-path thread-id answer refreshes the cache. Any
        // other dispatch that continues this thread retains it:
        // the calls that move the fiber mapping behind the answer
        // - switch, return-to-thread, run - block the caller and
        // hand the baton on, so they surface as a non-Continue
        // outcome or a resume boundary, and those drop it. That
        // is `mirror::SLOT_THREAD_ID`'s invariant, and it is what
        // lets a thread-id read after any Continue host call take
        // the fast form instead of crossing again.
        *self.thread_id_cache = thread_id_cache_after(
            *self.thread_id_cache,
            spec,
            &outcome,
            state.regs[0],
        );
        *self.tls_base_cache = tls_base_cache_after(
            *self.tls_base_cache,
            spec,
            &outcome,
            key,
            state.regs[0],
        );
        Ok(outcome)
    }

}

impl<H: ImportDispatch> DynarmicThread<H> {
    /// Handle to halt/invalidate this thread from another host
    /// thread while it runs.
    pub fn halt_handle(&self) -> Option<JitHandle> {
        self.backend.as_ref().map(|b| b.handle())
    }

    fn dispatcher(&mut self) -> ImportDispatcher<'_, H> {
        ImportDispatcher {
            shared: &self.shared,
            thid: self.thid,
            seeded_tp: self.seeded_tp,
            tp_change_logged: &mut self.tp_change_logged,
            last_import: &mut self.last_import,
            thread_id_cache: &mut self.thread_id_cache,
            tls_base_cache: &mut self.tls_base_cache,
        }
    }

    /// Dispatch after a run exit: the dispatch lanes round-trip
    /// so the dispatcher never borrows the backend.
    fn dispatch_import(
        &mut self,
        index: u32,
        mem_bytes: &mut [u8],
    ) -> Result<SvcOutcome, FiberEnd> {
        let mut state =
            SvcState::from_cpu(self.backend.as_ref().expect("backend present").state());
        let outcome = self.dispatcher().dispatch(index, &mut state, mem_bytes);
        state.apply_to(self.backend.as_mut().expect("backend present").state_mut());
        outcome
    }

    /// Start the next entry-sequence entry, if any remains.
    /// Preserves the full CPU state the previous entry left
    /// (registers, VFP/NEON, FPSCR, thread pointers) apart from
    /// r0..r3 (launch args on the last entry, zeroed before it),
    /// the fresh stack, the return sentinel in lr, pc and the
    /// Thumb bit. Returns false when the sequence is exhausted.
    fn advance_seq(&mut self) -> bool {
        let Some(entry) = self.pending_entries.pop() else {
            return false;
        };
        let last = self.pending_entries.is_empty();
        {
            let mut host = self.shared.host.lock().unwrap_or_else(|e| e.into_inner());
            host.set_current_thread(self.thid);
            host.thread_entry_starting(self.thid, last);
        }
        let thumb = self.shared.thumb_entries || entry & 1 != 0;
        let args = if last { self.seq_args } else { [0; 4] };
        let state = self.backend.as_mut().expect("backend present").state_mut();
        state.regs[..4].copy_from_slice(&args);
        state.regs[13] = self.stack_top;
        state.regs[14] = RETURN_ADDR;
        state.regs[15] = entry & !1;
        state.cpsr &= !CPSR_IT_MASK;
        if thumb {
            state.cpsr |= 1 << 5;
        } else {
            state.cpsr &= !(1 << 5);
        }
        self.pending_resume_code = false;
        true
    }

    /// Classify an SVC exit as one of the synthesized traps.
    /// Dynarmic reports the PC past the SVC (stub+2 in Thumb,
    /// stub+4 in ARM) and the CPSR Thumb bit as executed, so the
    /// stub is recovered from the PC and the immediate only has to
    /// agree on the trap kind. A genuine guest SVC, or a marker
    /// immediate at an address that is not that kind of stub, is
    /// not a trap and falls through to the error exit.
    fn svc_trap(&self, imm: u32) -> Option<SvcTrap> {
        let state = self.backend.as_ref().expect("backend present").state();
        let thumb = state.thumb();
        let stub = state.pc().wrapping_sub(if thumb { 2 } else { 4 });
        classify_trap(imm, thumb, stub, &self.shared.externs, &self.shared.redirects)
    }

    fn return_to_caller(&mut self) {
        let state = self.backend.as_mut().expect("backend present").state_mut();
        return_to_caller_state(&mut state.regs, &mut state.cpsr);
    }
}

impl<H: ImportDispatch> GuestThread for DynarmicThread<H> {
    fn resume(&mut self) -> ThreadStep {
        if self.finished || self.backend.is_none() {
            return ThreadStep::Finished(FiberEnd::Returned(0));
        }
        // The thread-id cache does not survive a scheduler boundary:
        // another thread may have moved this thread's fiber mapping
        // while it was not running.
        self.thread_id_cache = None;
        // The TLS base is keyed by the same logical thread.
        self.tls_base_cache = None;
        // The scheduler may have advanced the clock while this
        // thread was not running (quantum charge, flip, idle
        // jump), outside any dispatch that would publish it, so
        // the published clock is invalidated and the first clock
        // read of the resume crosses to refill it. The other
        // globals move only inside a dispatch, which publishes
        // them, so they survive the boundary (see `FastGlobals`).
        self.shared.fast_globals.invalidate_clock();
        // Context switch: drop any load-exclusive record, exactly
        // as the old engine's per-resume monitor clear. Exits inside
        // the resume (imports, guest calls, hints that continue) do
        // not clear it; only the scheduler boundary does.
        self.backend
            .as_mut()
            .expect("backend present")
            .clear_exclusive();
        let shared = self.shared.clone();
        // No memory lock for the resume: the guest memory is
        // shared (see `SharedGuestMem`), so this resume blocks
        // neither a host access nor another guest thread's resume.
        // Each use below takes a transient view.
        if self.pending_resume_code {
            self.pending_resume_code = false;
            let code = {
                let mut host = shared.host.lock().unwrap_or_else(|e| e.into_inner());
                host.set_current_thread(self.thid);
                host.take_resume_code(self.thid)
            };
            if let Some(code) = code {
                self.backend
                    .as_mut()
                    .expect("backend present")
                    .state_mut()
                    .regs[0] = code;
            }
        }
        // The quantum spans the whole resume: host-call, hint and ISB
        // exits do not refill it, so a spinning guest still preempts.
        let start_ticks = self
            .backend
            .as_ref()
            .expect("backend present")
            .ticks_used_total();
        // Consecutive cache-invalidation exits that retired no
        // ticks (an external writer invalidating in a flood): cap
        // them so the resume still suspends and the scheduler, not
        // the invalidator, decides what runs next.
        let mut stalled_invalidations = 0u32;
        let mut last_ticks = start_ticks;
        loop {
            let used = self
                .backend
                .as_ref()
                .expect("backend present")
                .ticks_used_total()
                .saturating_sub(start_ticks);
            if used >= shared.quantum_ticks {
                return ThreadStep::Suspended(Stop::Quantum);
            }
            let budget = shared.quantum_ticks - used;
            if !shared.first_run_logged.load(Ordering::Relaxed)
                && !shared.first_run_logged.swap(true, Ordering::Relaxed)
            {
                let state = self.backend.as_ref().expect("backend present").state();
                tracing::info!(
                    target: "vitars::status",
                    "dynarmic: first run entry thid={} pc={:#x} thumb={} sp={:#x} lr={:#x} budget={budget}",
                    self.thid,
                    state.pc(),
                    state.thumb(),
                    state.regs[13],
                    state.regs[14]
                );
            }
            // An import the inline handler already dispatched,
            // halted for the resume to apply (see the handler).
            let mut pending: Option<(u32, Result<SvcOutcome, FiberEnd>)> = None;
            let exit = {
                let mut view = MemView {
                    bytes: shared.mem.view_mut(),
                    base: shared.base,
                    externs: &shared.externs,
                    redirects: &shared.redirects,
                    code_pages: &shared.code_pages,
                    fetched: &shared.fetched,
                    fetched_page: None,
                    page_table: shared.page_table.as_deref(),
                    dirty: &shared.dirty,
                    stats: &shared.stats,
                    code_dirty: DirtyRanges::default(),
                };
                shared.stats.run_exits.fetch_add(1, Ordering::Relaxed);
                let backend = self.backend.as_mut().expect("backend present");
                let exit = if shared.inline_imports.load(Ordering::Relaxed) {
                    // Dispatch Continue imports and jump redirects
                    // inside the SVC callback: one JIT exit per
                    // quantum or non-Continue outcome, not per
                    // import or redirect. The dispatcher borrows
                    // thread fields apart from
                    // the backend, which is mid-run.
                    let mut dispatcher = ImportDispatcher {
                        shared: &shared,
                        thid: self.thid,
                        seeded_tp: self.seeded_tp,
                        tp_change_logged: &mut self.tp_change_logged,
                        last_import: &mut self.last_import,
                        thread_id_cache: &mut self.thread_id_cache,
                        tls_base_cache: &mut self.tls_base_cache,
                    };
                    let mut handler = |imm: u32,
                                       state: &mut SvcState,
                                       mem: &mut dyn GuestMemory|
                     -> SvcAction {
                        let thumb = state.thumb();
                        let stub = state.pc().wrapping_sub(if thumb { 2 } else { 4 });
                        let trap = classify_trap(
                            imm,
                            thumb,
                            stub,
                            &dispatcher.shared.externs,
                            &dispatcher.shared.redirects,
                        );
                        // Return and genuine SVCs halt exactly as
                        // without a handler. A redirect jumps here,
                        // unless guest stores this run wrote over
                        // fetched code: then it halts untouched, so
                        // the resume invalidates the stale blocks
                        // and classifies the stub again before
                        // applying the jump.
                        let index = match trap {
                            Some(SvcTrap::Redirect(target, target_thumb))
                                if !mem.code_written() =>
                            {
                                jump_to_redirect_state(&mut state.regs, &mut state.cpsr, target, target_thumb);
                                return SvcAction::Continue;
                            }
                            Some(SvcTrap::Extern(index)) => index,
                            _ => return SvcAction::Halt,
                        };
                        let code_written = mem.code_written();
                        let Some(bytes) = mem.bytes_mut() else {
                            return SvcAction::Halt;
                        };
                        match dispatcher.dispatch(index, state, bytes) {
                            Ok(SvcOutcome::Continue) if !code_written => {
                                // A host write over fetched code
                                // already queued its invalidation
                                // and halt bit inside dispatch, so
                                // this Continue still stops at the
                                // block boundary before any stale
                                // block can run.
                                return_to_caller_state(&mut state.regs, &mut state.cpsr);
                                dispatcher
                                    .shared
                                    .stats
                                    .inline_imports
                                    .fetch_add(1, Ordering::Relaxed);
                                SvcAction::Continue
                            }
                            outcome => {
                                // Non-Continue, or guest code
                                // writes to invalidate first: halt
                                // with the outcome recorded; the
                                // resume applies it without
                                // re-dispatching.
                                pending = Some((index, outcome));
                                SvcAction::Halt
                            }
                        }
                    };
                    backend.run_with_svc_handler(&mut view, budget, &mut handler)
                } else {
                    backend.run(&mut view, budget)
                };
                // Guest stores into code pages this run: drop the
                // stale blocks on every thread before the exit is
                // handled and anything executes again.
                shared.invalidate_dirty(view.code_dirty, InvalWriter::Guest);
                exit
            };
            if !shared.first_exit_logged.load(Ordering::Relaxed)
                && !shared.first_exit_logged.swap(true, Ordering::Relaxed)
            {
                let backend = self.backend.as_ref().expect("backend present");
                tracing::info!(
                    target: "vitars::status",
                    "dynarmic: first exit {exit:?} thid={} pc={:#x} ticks={}",
                    self.thid,
                    backend.state().pc(),
                    backend.ticks_used_total()
                );
            }
            // The inline handler dispatched this import and
            // halted with its outcome recorded: apply it, never
            // re-dispatch. Guest code writes were invalidated
            // above, before this runs anything again.
            if matches!(exit, Exit::Svc { .. })
                && let Some((index, outcome)) = pending.take()
            {
                let applied = match outcome {
                    Ok(outcome) => self.apply_outcome(index, outcome, shared.mem.view_mut()),
                    Err(end) => Err(end),
                };
                match applied {
                    Ok(Some(step)) => return step,
                    Ok(None) => continue,
                    Err(end) => return ThreadStep::Finished(end),
                }
            }
            debug_assert!(pending.is_none(), "pending outcome without an SVC exit");
            // Classified once: the match guards and the
            // handlers read this, not the maps again.
            let trap = match exit {
                Exit::Svc { imm } => self.svc_trap(imm),
                _ => None,
            };
            match exit {
                Exit::Quantum => {
                    return ThreadStep::Suspended(Stop::Quantum);
                }
                Exit::CacheInvalidation => {
                    // An external invalidation interrupted the run;
                    // Dynarmic has already performed it. Continue
                    // inside the resume (the quantum still bounds
                    // it) unless invalidations arrive with no guest
                    // progress between them.
                    let ticks = self
                        .backend
                        .as_ref()
                        .expect("backend present")
                        .ticks_used_total();
                    if ticks == last_ticks {
                        stalled_invalidations += 1;
                        if stalled_invalidations > 64 {
                            return ThreadStep::Suspended(Stop::Quantum);
                        }
                    } else {
                        stalled_invalidations = 0;
                        last_ticks = ticks;
                    }
                }
                Exit::CacheMaintenance { addr } => {
                    shared
                        .stats
                        .maintenance_exits
                        .fetch_add(1, Ordering::Relaxed);
                    // CP15 I-cache maintenance: broadcast, like
                    // hardware inner-shareable maintenance, then
                    // keep running inside this resume.
                    match addr {
                        Some(addr) => {
                            shared.invalidate_range(addr & !31, 32, InvalWriter::Maintenance);
                        }
                        None => shared.clear_all_caches(),
                    }
                }
                Exit::Hint(HintKind::Preload) => continue,
                Exit::Hint(HintKind::Yield)
                | Exit::Hint(HintKind::WaitForInterrupt)
                | Exit::Hint(HintKind::WaitForEvent) => {
                    return ThreadStep::Suspended(Stop::Quantum);
                }
                Exit::Hint(_) => continue,
                // Dirty ranges were already invalidated above; an ISB
                // alone writes nothing, so clearing every cache here
                // only forces a full recompile.
                Exit::InstructionBarrier => {
                    shared.stats.isb_exits.fetch_add(1, Ordering::Relaxed);
                }
                Exit::External => {
                    self.backend
                        .as_mut()
                        .expect("backend present")
                        .clear_external_halt();
                    return ThreadStep::Suspended(Stop::Quantum);
                }
                Exit::Svc { .. } if trap == Some(SvcTrap::Return) => {
                    let r0 = self.backend.as_ref().expect("backend present").state().regs[0];
                    let r1 = self.backend.as_ref().expect("backend present").state().regs[1];
                    if let Some(frame) = self.frames.pop() {
                        if frame.redispatch.is_none() {
                            // EXIT handler finished; restore and either
                            // run the next handler frame or finish.
                            *self.backend.as_mut().expect("backend present").state_mut() =
                                frame.saved;
                            if self.frames.is_empty() {
                                self.finished = true;
                                return ThreadStep::Finished(FiberEnd::Returned(
                                    self.return_code.unwrap_or(r0),
                                ));
                            }
                            if let Some(next) =
                                self.frames.last().and_then(|f| f.entry_state.clone())
                            {
                                *self.backend.as_mut().expect("backend present").state_mut() = next;
                            }
                            continue;
                        }
                        // Guest call returned: restore caller state,
                        // report, re-dispatch the same import.
                        *self.backend.as_mut().expect("backend present").state_mut() = frame.saved;
                        {
                            let mut host =
                                self.shared.host.lock().unwrap_or_else(|e| e.into_inner());
                            let slice = SliceMemory(shared.mem.view_mut());
                            host.guest_call_returned(self.thid, r0, r1, &slice, self.shared.base);
                        }
                        match self.handle_outcome(
                            frame.redispatch.expect("guest-call frame"),
                            shared.mem.view_mut(),
                        ) {
                            Ok(Some(step)) => return step,
                            Ok(None) => continue,
                            Err(end) => return ThreadStep::Finished(end),
                        }
                    }
                    // An intermediate sequence entry returned: advance
                    // to the next entry, preserving the register
                    // file, VFP state and thread pointers. EXIT
                    // handlers are owed only after the last entry.
                    if self.advance_seq() {
                        continue;
                    }
                    // Last (or only) entry returned: run EXIT event
                    // handlers first.
                    let handlers = {
                        let mut host = self.shared.host.lock().unwrap_or_else(|e| e.into_inner());
                        host.thread_return_calls(self.thid, r0)
                    };
                    if handlers.is_empty() {
                        self.finished = true;
                        return ThreadStep::Finished(FiberEnd::Returned(r0));
                    }
                    self.return_code = Some(r0);
                    let saved = self
                        .backend
                        .as_ref()
                        .expect("backend present")
                        .state()
                        .clone();
                    for call in handlers.into_iter().rev() {
                        let mut regs = saved.regs;
                        regs[13] = self.stack_top;
                        {
                            let protect =
                                |off: usize, len: usize| self.shared.protect_range(off, len);
                            let mut slice = HostMem::new(
                                shared.mem.view_mut(),
                                self.shared.base,
                                &self.shared.code_pages,
                                &self.shared.fetched,
                                &self.shared.dirty,
                                Some(&self.shared.stamp_map),
                                &protect,
                            );
                            call.seed(&mut regs, &mut slice, self.shared.base);
                            self.shared.invalidate_dirty(slice.dirty, InvalWriter::Host);
                        }
                        regs[14] = RETURN_ADDR;
                        regs[15] = call.entry & !1;
                        let mut entry_state = saved.clone();
                        entry_state.regs = regs;
                        entry_state.cpsr &= !CPSR_IT_MASK;
                        if call.entry & 1 != 0 {
                            entry_state.cpsr |= 1 << 5;
                        } else {
                            entry_state.cpsr &= !(1 << 5);
                        }
                        *self.backend.as_mut().expect("backend present").state_mut() =
                            entry_state.clone();
                        self.frames.push(CallFrame {
                            saved: saved.clone(),
                            redispatch: None,
                            entry_state: Some(entry_state),
                        });
                    }
                    continue;
                }
                Exit::Svc { .. } if matches!(trap, Some(SvcTrap::Extern(_))) => {
                    let Some(SvcTrap::Extern(index)) = trap else {
                        unreachable!("guard classified")
                    };
                    match self.handle_outcome(index, shared.mem.view_mut()) {
                        Ok(Some(step)) => return step,
                        Ok(None) => continue,
                        Err(end) => return ThreadStep::Finished(end),
                    }
                }
                Exit::Svc { .. } if matches!(trap, Some(SvcTrap::Redirect(..))) => {
                    // The target may itself be a stub; the next run
                    // traps again. Quantum accounting spans the
                    // jump, so a redirect cycle preempts.
                    let Some(SvcTrap::Redirect(target, thumb)) = trap else {
                        unreachable!("guard classified")
                    };
                    let state = self.backend.as_mut().expect("backend present").state_mut();
                    jump_to_redirect_state(&mut state.regs, &mut state.cpsr, target, thumb);
                    continue;
                }
                other => {
                    self.finished = true;
                    let backend = self.backend.as_ref().expect("backend present");
                    let state = backend.state();
                    let regs = state
                        .regs
                        .iter()
                        .enumerate()
                        .map(|(i, v)| format!("r{i}={v:#x}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    let last_import = match self.last_import {
                        Some((index, lr)) => format!("last_import={index}@{lr:#x}"),
                        None => "last_import=none".to_string(),
                    };
                    return ThreadStep::Finished(FiberEnd::Error(format!(
                        "dynarmic exit {other:?} at pc {:#x} thumb={} cpsr={:#x} fpscr={:#x} tp={:#x} ticks={} {last_import} {regs}",
                        state.pc(),
                        state.thumb(),
                        state.cpsr,
                        state.fpscr,
                        state.tpidruro,
                        backend.ticks_used_total()
                    )));
                }
            }
        }
    }
}

impl<H: ImportDispatch> DynarmicThread<H> {
    /// Dispatch one import and translate its outcome. `Ok(None)`
    /// keeps running inside this resume; `Ok(Some(step))` suspends.
    fn handle_outcome(
        &mut self,
        index: u32,
        mem_bytes: &mut [u8],
    ) -> Result<Option<ThreadStep>, FiberEnd> {
        let outcome = self.dispatch_import(index, mem_bytes)?;
        self.apply_outcome(index, outcome, mem_bytes)
    }

    /// Translate an already-dispatched import's outcome. The
    /// inline handler dispatches a non-Continue import inside
    /// the SVC callback and halts with the outcome recorded;
    /// this applies it after the run, never re-dispatching.
    fn apply_outcome(
        &mut self,
        index: u32,
        outcome: SvcOutcome,
        mem_bytes: &mut [u8],
    ) -> Result<Option<ThreadStep>, FiberEnd> {
        match outcome {
            SvcOutcome::Continue => {
                self.return_to_caller();
                Ok(None)
            }
            SvcOutcome::Flip => {
                self.return_to_caller();
                Ok(Some(ThreadStep::Suspended(Stop::Flip)))
            }
            SvcOutcome::Block => {
                self.pending_resume_code = true;
                self.return_to_caller();
                Ok(Some(ThreadStep::Suspended(Stop::Blocked)))
            }
            SvcOutcome::Reschedule => {
                self.return_to_caller();
                Ok(Some(ThreadStep::Suspended(Stop::Quantum)))
            }
            SvcOutcome::Halt => {
                self.finished = true;
                let r0 = self.backend.as_ref().expect("backend present").state().regs[0];
                Err(FiberEnd::ProcessHalt(r0))
            }
            SvcOutcome::ThreadExit => {
                let r0 = self.backend.as_ref().expect("backend present").state().regs[0];
                if self.frames.iter().any(|f| f.redispatch.is_none()) {
                    // An EXIT handler exited the thread itself: it
                    // ends with the code the entry returned, and any
                    // remaining handlers are skipped.
                    self.finished = true;
                    return Err(FiberEnd::ThreadExit(self.return_code.unwrap_or(r0)));
                }
                if !self.pending_entries.is_empty() {
                    // An intermediate sequence entry ended itself
                    // (a library `module_start` calling
                    // sceKernelExitThread): that ends the entry, not
                    // the thread. Any guest-call frames unwind with
                    // it, exactly as the fiber stack would.
                    self.frames.clear();
                    self.advance_seq();
                    return Ok(None);
                }
                self.finished = true;
                Err(FiberEnd::ThreadExit(r0))
            }
            SvcOutcome::Fatal(msg) => {
                self.finished = true;
                Err(FiberEnd::Error(msg))
            }
            SvcOutcome::CallGuest => {
                let call = {
                    let mut host = self.shared.host.lock().unwrap_or_else(|e| e.into_inner());
                    host.take_guest_call(self.thid)
                };
                let Some(call) = call else {
                    self.finished = true;
                    return Err(FiberEnd::Error(
                        "CallGuest outcome with no guest call queued".into(),
                    ));
                };
                let backend = self.backend.as_mut().expect("backend present");
                let saved = backend.state().clone();
                let mut regs = saved.regs;
                {
                    let protect = |off: usize, len: usize| self.shared.protect_range(off, len);
                    let mut slice =
                        HostMem::new(
                        mem_bytes, self.shared.base, &self.shared.code_pages,
                        &self.shared.fetched, &self.shared.dirty,
                        Some(&self.shared.stamp_map), &protect,
                    );
                    call.seed(&mut regs, &mut slice, self.shared.base);
                    self.shared.invalidate_dirty(slice.dirty, InvalWriter::Host);
                }
                regs[14] = RETURN_ADDR;
                regs[15] = call.entry & !1;
                let state = backend.state_mut();
                state.regs = regs;
                state.cpsr &= !CPSR_IT_MASK;
                if call.entry & 1 != 0 {
                    state.cpsr |= 1 << 5;
                } else {
                    state.cpsr &= !(1 << 5);
                }
                self.frames.push(CallFrame {
                    saved,
                    redispatch: Some(index),
                    entry_state: None,
                });
                Ok(None)
            }
        }
    }
}

// RuntimeMemory is used through SliceMemory; keep the trait in
// scope for dispatch signatures.
#[allow(dead_code)]
fn _runtime_memory(_: &dyn RuntimeMemory) {}

#[cfg(test)]
mod coherence_tests {
    use super::*;

    #[test]
    fn dirty_ranges_coalesce_and_cap() {
        let mut dirty = DirtyRanges::default();
        dirty.record(0x1000, 4);
        dirty.record(0x1004, 4); // adjacent ascending
        dirty.record(0x0FFC, 4); // adjacent descending
        dirty.record(0x1002, 2); // contained
        assert_eq!(dirty.ranges, vec![(0x0FFC, 0x1008)]);
        dirty.record(0x2000, 4); // disjoint
        assert_eq!(dirty.ranges.len(), 2);
        assert!(!dirty.is_empty());

        let mut dirty = DirtyRanges::default();
        for i in 0..MAX_DIRTY_RANGES as u32 {
            dirty.record(i * 0x1000, 4);
        }
        assert!(!dirty.overflow);
        dirty.record(0xFFFF_0000, 4);
        assert!(dirty.overflow, "past the cap, drop the whole cache");
        assert!(dirty.ranges.is_empty());
        assert!(!dirty.is_empty());
    }

    #[test]
    fn trap_classification_is_exact() {
        let mut externs: TrapMap<u32> = TrapMap::default();
        externs.insert(0x1000, 7);
        let mut redirects: TrapMap<(u32, bool)> = TrapMap::default();
        redirects.insert(0x2000, (0x3000, true));
        let thumb = |kind: TrapKind| kind.thumb_imm();
        let arm = |kind: TrapKind| kind.arm_imm();
        // Each kind at its own stub, in both modes, carrying
        // its payload from the one lookup.
        for (imm, is_thumb) in [(thumb(TrapKind::Extern), true), (arm(TrapKind::Extern), false)] {
            assert_eq!(
                classify_trap(imm, is_thumb, 0x1000, &externs, &redirects),
                Some(SvcTrap::Extern(7))
            );
        }
        assert_eq!(
            classify_trap(thumb(TrapKind::Redirect), true, 0x2000, &externs, &redirects),
            Some(SvcTrap::Redirect(0x3000, true))
        );
        assert_eq!(
            classify_trap(arm(TrapKind::Return), false, RETURN_ADDR, &externs, &redirects),
            Some(SvcTrap::Return)
        );
        // A marker at another kind's stub, at no stub, or in
        // the wrong mode's immediate is no trap; neither is a
        // genuine guest SVC.
        assert_eq!(
            classify_trap(thumb(TrapKind::Redirect), true, 0x1000, &externs, &redirects),
            None
        );
        assert_eq!(
            classify_trap(thumb(TrapKind::Extern), true, 0x4000, &externs, &redirects),
            None
        );
        assert_eq!(
            classify_trap(thumb(TrapKind::Return), true, 0x1000, &externs, &redirects),
            None
        );
        assert_eq!(
            classify_trap(arm(TrapKind::Extern), true, 0x1000, &externs, &redirects),
            None
        );
        assert_eq!(classify_trap(0, true, 0x1000, &externs, &redirects), None);
    }

    #[test]
    fn host_memory_is_direct() {
        // Dispatch memory is in-process; claiming otherwise runs the
        // browser prefetch overlay on every draw and resolve.
        let mut bytes = vec![0u8; 4096];
        let pages: Vec<AtomicU64> = (0..1).map(|_| AtomicU64::new(0)).collect();
        let tracker = DirtyTracker::new(4096);
        let fetched = FetchedCode::default();
        let mem = HostMem::new(&mut bytes, 0x8000_0000, &pages, &fetched, &tracker, None, &|_, _| {});
        assert!(mem.direct());
    }

    #[test]
    fn fetched_overlap_is_exact_at_word_granularity() {
        let fetched = FetchedCode::default();
        let base = 0x1_0000u32;
        // Fetch two words with a data word between them,
        // and one at the next page's last word.
        for addr in [base, base + 8, base + 0x1ffc] {
            let words = fetched.page(addr);
            let slot = ((addr % CODE_PAGE_BYTES as u32) / 4) as usize;
            words[slot / 64].fetch_or(1u64 << (slot % 64), Ordering::Relaxed);
        }
        assert!(fetched.overlaps(base, 4));
        assert!(fetched.overlaps(base + 2, 4), "straddle into a fetched word");
        assert!(!fetched.overlaps(base + 4, 4), "data between fetched words");
        assert!(!fetched.overlaps(base + 0x100, 0x100), "data in a code page");
        assert!(fetched.overlaps(base + 0x1ffc, 8), "page-end word, straddle out");
        assert!(!fetched.overlaps(base + 0x2000, 4));
        assert!(!fetched.overlaps(base, 0), "empty");
        // A wide write spanning the gap still overlaps.
        assert!(fetched.overlaps(base + 4, 8));
    }

    #[test]
    fn code_page_filter_is_exact() {
        let base = 0x1_0000;
        let pages: Vec<AtomicU64> = (0..4).map(|_| AtomicU64::new(0)).collect();
        // Mark page 1 (base + 4096) as fetched code.
        pages[0].store(1 << 1, Ordering::Relaxed);
        assert!(touches_code_page(&pages, base, base + 0x1000, 4));
        assert!(
            touches_code_page(&pages, base, base + 0x0FFE, 4),
            "straddle in"
        );
        assert!(
            touches_code_page(&pages, base, base + 0x1FFE, 4),
            "straddle out"
        );
        assert!(!touches_code_page(&pages, base, base, 4));
        assert!(!touches_code_page(&pages, base, base + 0x2000, 4));
        assert!(
            !touches_code_page(&pages, base, base - 4, 4),
            "below region"
        );
        assert!(!touches_code_page(&pages, base, base + 0x1000, 0), "empty");
    }

    /// The epoch race a proving worker opens, closed by the
    /// landing accounting: a stamper that loaded the old epoch
    /// is paused before its page store while the prover arms
    /// the next epoch and scans clean. Recording the armed
    /// stamp there read clean over the changed bytes for ever;
    /// the activity check declines instead, the recorded stamp
    /// stays where it was, and the landed stamp reads dirty
    /// against it.
    #[test]
    fn a_paused_stamp_landing_declines_the_proof() {
        use std::sync::Barrier;
        let tracker = Arc::new(DirtyTracker::new(0x1_0000));
        let (recorded, wrapped) = tracker.bump_epoch().expect("epoch");
        assert!(!wrapped);
        let loaded = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let stamper = {
            let tracker = tracker.clone();
            let loaded = loaded.clone();
            let release = release.clone();
            std::thread::spawn(move || {
                let guard = tracker.begin_stamp_ranges(&[(0x8000, 0x1000)]);
                let epoch = tracker.epoch();
                loaded.wait();
                release.wait();
                tracker.stamps[8].store(epoch, Ordering::SeqCst);
                drop(guard);
            })
        };
        loaded.wait();
        // The prover arms and scans while the landing is paused.
        let (armed, wrapped) = tracker.bump_epoch().expect("epoch");
        assert!(!wrapped);
        let before = tracker.activity();
        assert_eq!(tracker.dirty_since(0x8000, 0x1000, recorded), Some(false));
        let after = tracker.activity();
        // The proof declines: it does not record `armed`.
        assert!(
            !before.quiescent() || after != before,
            "activity must expose the paused landing: {before:?} -> {after:?}"
        );
        release.wait();
        stamper.join().expect("stamper");
        // The hazard the decline avoided, and the answer the
        // un-advanced recording gives for ever after.
        assert_eq!(tracker.dirty_since(0x8000, 0x1000, armed), Some(false));
        assert_eq!(tracker.dirty_since(0x8000, 0x1000, recorded), Some(true));
        assert!(tracker.activity().quiescent());
    }

    /// A landing that completes between the prover's scan and
    /// its second activity read moves the completion count, so
    /// the proof declines there too - and a stamper starting
    /// after that read loads the armed epoch, so its stamp
    /// reads dirty against the recording.
    #[test]
    fn a_landing_completing_during_the_scan_declines_the_proof() {
        let tracker = DirtyTracker::new(0x1_0000);
        let (recorded, _) = tracker.bump_epoch().expect("epoch");
        let (armed, _) = tracker.bump_epoch().expect("epoch");
        let before = tracker.activity();
        assert_eq!(tracker.dirty_since(0x8000, 0x1000, recorded), Some(false));
        // The stamper that loaded the pre-arm epoch lands now,
        // bytes and all, and completes.
        {
            let guard = tracker.begin_stamp_ranges(&[(0x8000, 0x1000)]);
            tracker.stamps[8].store(recorded, Ordering::SeqCst);
            drop(guard);
        }
        assert_ne!(tracker.activity(), before, "completion must move activity");
        assert_eq!(tracker.dirty_since(0x8000, 0x1000, armed), Some(false));
        assert_eq!(tracker.dirty_since(0x8000, 0x1000, recorded), Some(true));
        // A stamper starting after a quiescent check stamps the
        // armed epoch itself.
        let before = tracker.activity();
        assert!(before.quiescent());
        {
            let guard = tracker.begin_stamp_ranges(&[(0x8000, 0x1000)]);
            tracker.stamp_range_held(&guard, 0x9000, 0x1000);
        }
        assert_eq!(tracker.dirty_since(0x9000, 0x1000, armed), Some(true));
    }

    /// A landing over pages disjoint from a proof's range
    /// does not decline it: the guest running beside the
    /// proving worker lands stamps somewhere in the region
    /// constantly, and accounting those against every proof
    /// made each one decline, retry, and miss. A landing over
    /// the range itself - or the page below it, whose stamp
    /// the scan folds in - still declines, in flight and on
    /// completion alike.
    #[test]
    fn a_disjoint_landing_does_not_decline_the_proof() {
        // 4 MiB: the proof range and the far landing sit in
        // different accounting spans, with room either side.
        let tracker = DirtyTracker::new(0x40_0000);
        let proof = (0x8_0000usize, 0x1_0000usize);
        let before = tracker.activity_range(proof.0, proof.1);
        assert!(before.quiescent());
        // Far landing, paused in flight across the scan.
        let far = tracker.begin_stamp_ranges(&[(0x30_0000, 4)]);
        assert_eq!(
            tracker.activity_range(proof.0, proof.1),
            before,
            "a disjoint landing in flight declines nothing"
        );
        drop(far);
        assert_eq!(
            tracker.activity_range(proof.0, proof.1),
            before,
            "a disjoint landing completing declines nothing"
        );
        assert!(
            !tracker.activity().quiescent() || tracker.activity().completed > 0,
            "the landing still happened, globally"
        );
        // Overlapping landing: in flight declines, and its
        // completion moves the range accounting.
        let near = tracker.begin_stamp_ranges(&[(proof.0 + 0x8000, 4)]);
        assert!(!tracker.activity_range(proof.0, proof.1).quiescent());
        drop(near);
        let after_near = tracker.activity_range(proof.0, proof.1);
        assert!(after_near.quiescent());
        assert_ne!(after_near, before, "completion over the range counts");
        // The page below the range: its stamp is folded into
        // the scan, so a landing there declines too.
        let below = tracker.begin_stamp_ranges(&[(proof.0 - 4, 4)]);
        assert!(
            !tracker.activity_range(proof.0, proof.1).quiescent(),
            "the overhang page is part of the proof"
        );
        drop(below);
        // A multi-range landing is accounted over each range:
        // one far, one over the proof.
        let both = tracker.begin_stamp_ranges(&[(0x30_0000, 4), (proof.0, 4)]);
        assert!(!tracker.activity_range(proof.0, proof.1).quiescent());
        drop(both);
    }

    /// Wrap and rebase under a paused landing: the renumber
    /// proceeds, the activity check declines the proof, and
    /// the stamp that lands afterwards - carrying the
    /// pre-renumber epoch - reads dirty against every
    /// renumbered recording.
    #[test]
    fn wrap_and_rebase_under_a_paused_landing_stay_dirty() {
        // Wrap: epoch 254, the arm zeroes the map and restarts.
        let tracker = DirtyTracker::new(0x1_0000);
        tracker.epoch.store(254, Ordering::SeqCst);
        let guard = tracker.begin_stamp_ranges(&[(0x8000, 0x1000)]);
        let loaded = tracker.epoch();
        let (armed, wrapped) = tracker.bump_epoch().expect("epoch");
        assert!(wrapped);
        assert_eq!(armed, 1);
        assert!(!tracker.activity().quiescent(), "landing still in flight");
        tracker.stamps[8].store(loaded, Ordering::SeqCst);
        drop(guard);
        assert_eq!(tracker.dirty_since(0x8000, 0x1000, armed), Some(true));
        // Rebase: epoch 253 renumbered by floor 125, a recording
        // of 200 renumbered to 76.
        let tracker = DirtyTracker::new(0x1_0000);
        tracker.epoch.store(253, Ordering::SeqCst);
        let guard = tracker.begin_stamp_ranges(&[(0x8000, 0x1000)]);
        let loaded = tracker.epoch();
        let rebased = tracker.rebase_epoch(125).expect("epoch");
        assert_eq!(rebased, 129);
        assert!(!tracker.activity().quiescent(), "landing still in flight");
        tracker.stamps[8].store(loaded, Ordering::SeqCst);
        drop(guard);
        assert_eq!(tracker.dirty_since(0x8000, 0x1000, 76), Some(true));
        assert_eq!(tracker.dirty_since(0x8000, 0x1000, rebased), Some(true));
    }

    /// A registered stack page reads dirty for every stamp,
    /// across epoch advances, a rebase and a wrap, and offering
    /// the same range again - as every epoch arm does - is no
    /// landing, so it cannot decline a proof it overlaps. A
    /// genuinely new range is one landing.
    #[test]
    fn stack_registration_is_permanent_and_repeat_is_no_landing() {
        let tracker = DirtyTracker::new(0x10_0000);
        let (stamp, _) = tracker.bump_epoch().expect("epoch");
        tracker.note_stack_range(0x8_0000, 0x2_0000);
        let after_first = tracker.activity();
        assert_eq!(after_first.completed, 1, "new range is one landing");
        assert_eq!(tracker.dirty_since(0x8_1000, 0x1000, stamp), Some(true));
        // One page above the stack: the overhang page is stack.
        assert_eq!(tracker.dirty_since(0xA_0000, 0x1000, stamp), Some(true));
        assert_eq!(tracker.dirty_since(0xA_1000, 0x1000, stamp), Some(false));
        // Repeat offers, including a coalesced wider offer that
        // only extends the tail: one more landing, for the tail.
        for _ in 0..13 {
            tracker.note_stack_range(0x8_0000, 0x2_0000);
        }
        assert_eq!(tracker.activity(), after_first, "repeat is no landing");
        tracker.note_stack_range(0x8_0000, 0x2_1000);
        assert_eq!(tracker.activity().completed, 2, "new tail is one landing");
        tracker.note_stack_range(0x8_0000, 0x2_1000);
        assert_eq!(tracker.activity().completed, 2);
        // Advances, rebase and wrap never clear it.
        let (stamp, _) = tracker.bump_epoch().expect("epoch");
        assert_eq!(tracker.dirty_since(0x8_1000, 0x1000, stamp), Some(true));
        tracker.epoch.store(253, Ordering::SeqCst);
        let rebased = tracker.rebase_epoch(125).expect("epoch");
        assert_eq!(tracker.dirty_since(0x8_1000, 0x1000, rebased), Some(true));
        tracker.epoch.store(254, Ordering::SeqCst);
        let (wrapped, did_wrap) = tracker.bump_epoch().expect("epoch");
        assert!(did_wrap);
        assert_eq!(tracker.dirty_since(0x8_1000, 0x1000, wrapped), Some(true));
        // The runs form names the stack pages dirty too.
        let mut runs = Vec::new();
        tracker
            .dirty_runs_since(0x7_F000, 0x3_000, wrapped, &mut runs)
            .expect("runs");
        assert_eq!(runs, vec![(0x1000, 0x3000)]);
    }

    /// A stack range crossing a 64-page boundary names
    /// exactly its pages dirty in both scan forms: the page
    /// below the stack, the pages either side of the
    /// boundary and the overhang page above it.
    #[test]
    fn stack_pages_crossing_a_word_boundary_read_exactly() {
        // Pages 60..=68 registered, crossing page 64.
        let tracker = DirtyTracker::new(0x10_0000);
        tracker.note_stack_range(60 * 0x1000, 9 * 0x1000);
        for page in [58usize, 59, 70] {
            assert_eq!(
                tracker.dirty_since(page * 0x1000, 0x1000, 1),
                Some(false),
                "page {page} is not stack and its page below is not either"
            );
        }
        // Page 69 is clean itself but its page below is stack.
        for page in 60..=69usize {
            assert_eq!(
                tracker.dirty_since(page * 0x1000, 0x1000, 1),
                Some(true),
                "page {page} reads dirty"
            );
        }
        let mut runs = Vec::new();
        tracker
            .dirty_runs_since(56 * 0x1000, 16 * 0x1000, 1, &mut runs)
            .expect("runs");
        assert_eq!(runs, vec![(4 * 0x1000, 14 * 0x1000)]);
    }

    /// Stamp-scan bench, ignored, local synthetic: the
    /// logged frame's 535 compare ranges of 32 pages, each
    /// written identically on one page, scanned the way a
    /// present scans them - the stamp proof's `dirty_since`
    /// declining dirty, then the compare naming the dirty
    /// runs. Counts asserted exact, times this host's.
    #[test]
    #[ignore = "bench: run explicitly with --ignored"]
    fn bench_stamp_scan_535_ranges() {
        const RANGES: usize = 535;
        const PAGE: usize = 0x1000;
        const ROUNDS: usize = 1000;
        let tracker = DirtyTracker::new(22_000 * PAGE);
        // A stack far from every range, as a run registers.
        tracker.note_stack_range(21_900 * PAGE, 64 * PAGE);
        for i in 0..RANGES {
            tracker.stamps[8 + i * 40].store(9, Ordering::SeqCst);
        }
        let mut runs = Vec::new();
        let started = std::time::Instant::now();
        let mut dirty = 0usize;
        let mut run_bytes = 0usize;
        for _ in 0..ROUNDS {
            for i in 0..RANGES {
                let off = (8 + i * 40) * PAGE;
                if tracker.dirty_since(off, 32 * PAGE, 5) == Some(true) {
                    dirty += 1;
                }
                runs.clear();
                tracker
                    .dirty_runs_since(off, 32 * PAGE, 5, &mut runs)
                    .expect("runs");
                run_bytes += runs.iter().map(|(a, b)| b - a).sum::<usize>();
            }
        }
        eprintln!(
            "stamp scan bench (local synthetic): {ROUNDS} presents of {RANGES} dirty 32-page ranges, dirty_since + dirty_runs_since in {:?}",
            started.elapsed()
        );
        assert_eq!(dirty, ROUNDS * RANGES);
        // One dirty page and its overhang page a range.
        assert_eq!(run_bytes, ROUNDS * RANGES * 2 * PAGE);
    }

    /// A write over no armed page registers no landing and
    /// stamps nothing - the skip the stamp discipline now
    /// takes - while the same write over an armed page, or
    /// spanning into one, stamps before its bytes under one
    /// landing, as every write once did.
    #[test]
    fn unarmed_write_skips_the_landing_armed_write_stamps() {
        let tracker = DirtyTracker::new(0x1_0000);
        let (recorded, _) = tracker.bump_epoch().expect("epoch");
        let before = tracker.activity();
        let mut bytes = [0u8; 4];
        tracker.write_stamped(0x8000, 4, || bytes = [7; 4]);
        assert_eq!(bytes, [7; 4], "the write itself still lands");
        assert_eq!(tracker.activity(), before, "no landing registered");
        assert_eq!(
            tracker.dirty_since(0x8000, 0x1000, recorded),
            Some(false),
            "no stamp landed either"
        );
        // Armed: one landing, and the page reads dirty.
        tracker.protected[8].store(true, Ordering::SeqCst);
        tracker.write_stamped(0x8000, 4, || bytes = [9; 4]);
        assert_eq!(tracker.activity().completed, before.completed + 1);
        assert_eq!(tracker.dirty_since(0x8000, 0x1000, recorded), Some(true));
        // Spanning from an unarmed page into an armed one
        // stamps the whole range under one landing.
        let tracker = DirtyTracker::new(0x1_0000);
        let (recorded, _) = tracker.bump_epoch().expect("epoch");
        tracker.protected[9].store(true, Ordering::SeqCst);
        tracker.write_stamped(0x8FFC, 8, || {});
        assert_eq!(tracker.activity().completed, 1);
        assert_eq!(tracker.dirty_since(0x8000, 0x1000, recorded), Some(true));
        assert_eq!(tracker.dirty_since(0x9000, 0x1000, recorded), Some(true));
    }

    /// The establishment race the recheck closes: a write
    /// that found its page unarmed, whose bytes land while an
    /// establishment arms the page and reads the old bytes,
    /// stamps on the recheck at the current epoch, so the
    /// proof against the stamp that establishment records
    /// reads dirty and re-reads instead of calling the stale
    /// snapshot clean for ever. The multi-range form a fast
    /// plan takes behaves the same when any destination arms
    /// mid-write, and registers nothing when none does.
    #[test]
    fn arm_during_unarmed_write_stamps_on_the_recheck() {
        let tracker = DirtyTracker::new(0x1_0000);
        let (scene, _) = tracker.bump_epoch().expect("epoch");
        tracker.write_stamped(0x8000, 4, || {
            // The establishment arms after the write's check
            // and before its recheck, over bytes it read
            // before this write landed.
            tracker.protected[8].store(true, Ordering::SeqCst);
        });
        assert_eq!(tracker.activity().completed, 1, "the recheck stamped");
        assert_eq!(
            tracker.dirty_since(0x8000, 0x1000, scene),
            Some(true),
            "dirty against the establishment's recorded stamp"
        );
        // Multi-range: no destination armed, no landing.
        let tracker = DirtyTracker::new(0x1_0000);
        let (scene, _) = tracker.bump_epoch().expect("epoch");
        tracker.write_stamped_ranges(&[(0x8000, 4), (0x9000, 4)], || {});
        assert_eq!(tracker.activity().completed, 0);
        assert_eq!(tracker.dirty_since(0x8000, 0x2000, scene), Some(false));
        // One destination arms mid-write: every range stamps.
        tracker.write_stamped_ranges(&[(0x8000, 4), (0x9000, 4)], || {
            tracker.protected[9].store(true, Ordering::SeqCst);
        });
        assert_eq!(tracker.activity().completed, 1);
        assert_eq!(tracker.dirty_since(0x8000, 0x1000, scene), Some(true));
        assert_eq!(tracker.dirty_since(0x9000, 0x1000, scene), Some(true));
    }

    /// The shared pieces one `MemView` borrows, for the exclusive
    /// tests: no traps, no code pages, no page table.
    struct ViewParts {
        externs: TrapMap<u32>,
        redirects: TrapMap<(u32, bool)>,
        code_pages: Vec<AtomicU64>,
        fetched: FetchedCode,
        dirty: DirtyTracker,
        stats: GuestStats,
    }

    impl ViewParts {
        fn new(mem_len: usize) -> Self {
            Self {
                externs: TrapMap::default(),
                redirects: TrapMap::default(),
                code_pages: (0..mem_len / CODE_PAGE_BYTES / 64 + 1)
                    .map(|_| AtomicU64::new(0))
                    .collect(),
                fetched: FetchedCode::default(),
                dirty: DirtyTracker::new(mem_len),
                stats: GuestStats::default(),
            }
        }

        fn view<'a>(&'a self, bytes: &'a mut [u8], base: u32) -> MemView<'a> {
            MemView {
                bytes,
                base,
                externs: &self.externs,
                redirects: &self.redirects,
                code_pages: &self.code_pages,
                fetched: &self.fetched,
                fetched_page: None,
                page_table: None,
                dirty: &self.dirty,
                stats: &self.stats,
                code_dirty: DirtyRanges::default(),
            }
        }
    }

    #[test]
    fn exclusive_stores_keep_the_baton_semantics() {
        let parts = ViewParts::new(0x1_0000);
        // Word-backed so the guest region is naturally aligned,
        // as the engine's own region is.
        let mut words = vec![0u64; 0x2000];
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), 0x1_0000) };
        let mut view = parts.view(bytes, 0x1000);
        // A match stores, a mismatch does not, at every width.
        assert_eq!(view.write_exclusive32(0x2000, 7, 0), Ok(true));
        assert_eq!(view.write_exclusive32(0x2000, 9, 0), Ok(false));
        assert_eq!(view.read32(0x2000), Ok(7));
        assert_eq!(view.write_exclusive64(0x2008, 1 << 40, 0), Ok(true));
        assert_eq!(view.write_exclusive16(0x2010, 0xBEEF, 0), Ok(true));
        assert_eq!(view.write_exclusive8(0x2012, 0x5A, 0), Ok(true));
        // An unaligned exclusive completes as it always has on the
        // baton engine, and addresses outside the region fault.
        assert_eq!(view.write_exclusive32(0x2001, 3, 0), Ok(true));
        assert_eq!(view.read32(0x2001), Ok(3));
        assert_eq!(view.write_exclusive32(0x0FFC, 1, 0), Err(MemFault));
        assert_eq!(view.write_exclusive32(0x1_1000, 1, 0), Err(MemFault));
        // One callback per exclusive, a second for the store that
        // landed, plus the reads above: 5 stored, 1 refused,
        // 2 faulted, 2 reads.
        assert_eq!(parts.stats.data_callbacks.load(Ordering::Relaxed), 15);
    }

    /// The SMP prerequisite for guest exclusives: cores racing one
    /// word through LDREX/STREX-shaped increments lose none. A
    /// read-then-write exclusive lets two stores both succeed on
    /// the same expected value and the total falls short.
    #[test]
    fn exclusive_stores_increment_exactly_under_contention() {
        const THREADS: u32 = 8;
        const EACH: u32 = 20_000;
        const BASE: u32 = 0x1000;
        const ADDR: u32 = BASE + 0x2000;
        let parts = ViewParts::new(0x1_0000);
        let mut words = vec![0u64; 0x2000];
        struct Shared(*mut u8);
        // SAFETY: every thread reaches the bytes only through its
        // own view's exclusive store on the one word, which is the
        // concurrent access under test; the buffer outlives the
        // scoped threads.
        unsafe impl Send for Shared {}
        unsafe impl Sync for Shared {}
        let shared = Shared(words.as_mut_ptr().cast::<u8>());
        std::thread::scope(|scope| {
            for _ in 0..THREADS {
                let (parts, shared) = (&parts, &shared);
                scope.spawn(move || {
                    // SAFETY: see `Shared`.
                    let slice = unsafe { std::slice::from_raw_parts_mut(shared.0, 0x1_0000) };
                    let mut view = parts.view(slice, BASE);
                    for _ in 0..EACH {
                        loop {
                            let cur = view.read32(ADDR).expect("in region");
                            if view
                                .write_exclusive32(ADDR, cur + 1, cur)
                                .expect("in region")
                            {
                                break;
                            }
                        }
                    }
                });
            }
        });
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), 0x1_0000) };
        let mut view = parts.view(bytes, BASE);
        assert_eq!(view.read32(ADDR), Ok(THREADS * EACH));
    }

    /// The thread-id cache against a mock host: a host answer
    /// fills it, Continue dispatches - host and fast alike -
    /// retain it so the next thread-id read is fast, and Block,
    /// Flip and the resume boundary drop it, so a fiber switch
    /// that moved the mapping is answered fresh with the new id.
    #[test]
    fn thread_id_cache_survives_continue_and_drops_at_boundaries() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Script {
            Continue,
            Block,
            Flip,
            Reschedule,
        }
        struct MockHost {
            thread_id: u32,
            script: Script,
            dispatches: u32,
        }
        impl ImportDispatch for MockHost {
            fn dispatch(
                &mut self,
                index: u32,
                regs: &mut [u32; 16],
                _vfp: &mut [u32; 16],
                _mem: &mut dyn RuntimeMemory,
                _base: u32,
            ) -> SvcOutcome {
                self.dispatches += 1;
                if index == 0 {
                    regs[0] = self.thread_id;
                    return SvcOutcome::Continue;
                }
                if index == 3 {
                    // The TLS slot array at 0x8000, key in r0.
                    regs[0] = 0x8000 + regs[0] * 4;
                    return SvcOutcome::Continue;
                }
                regs[0] = 0;
                match self.script {
                    Script::Continue => SvcOutcome::Continue,
                    Script::Block => SvcOutcome::Block,
                    Script::Flip => SvcOutcome::Flip,
                    Script::Reschedule => SvcOutcome::Reschedule,
                }
            }
        }
        const BASE: u32 = 0x1000_0000;
        let host = Arc::new(Mutex::new(MockHost {
            thread_id: 0x1111,
            script: Script::Continue,
            dispatches: 0,
        }));
        let dirty = Arc::new(DirtyTracker::new(0x1_0000));
        let shared = Shared {
            host: host.clone(),
            externs: TrapMap::default(),
            redirects: TrapMap::default(),
            // 0: thread id, 1: a host-only call, 2: a fast
            // scalar, 3: a TLS slot address.
            fast_imports: vec![
                Some(FastImport::ThreadId),
                None,
                Some(FastImport::Scalar { offset: 0 }),
                Some(FastImport::TlsAddr),
            ],
            inline_imports: AtomicBool::new(true),
            thumb_entries: false,
            backend_pool: Mutex::new(Vec::new()),
            monitor: Monitor::new(16).expect("monitor"),
            quantum_ticks: 0,
            code_cache_size: 0,
            spawn_count: AtomicU64::new(0),
            import_count: AtomicU64::new(0),
            first_run_logged: AtomicBool::new(false),
            first_exit_logged: AtomicBool::new(false),
            fast_globals: FastGlobals::default(),
            memory: SharedMemory {
                base: BASE,
                mem_len: 0x1_0000,
                code_pages: vec![AtomicU64::new(0)].into(),
                fetched: Arc::new(FetchedCode::default()),
                page_table: None,
                stamp_map: Arc::new(EngineStampMap(dirty.clone())),
                dirty,
                handles: Arc::new(Mutex::new(Vec::new())),
                stats: Arc::new(GuestStats::default()),
                mem: Arc::new(SharedGuestMem::zeroed(0x1_0000)),
            },
        };
        let mut cache = None;
        let mut tls_cache = None;
        let mut logged = false;
        let mut last_import = None;
        let mut mem = vec![0u8; 0x1_0000];
        let mut run = |cache: &mut Option<u32>, tls_cache: &mut Option<u32>, index: u32| {
            let mut dispatcher = ImportDispatcher {
                shared: &shared,
                thid: 7,
                seeded_tp: 0,
                tp_change_logged: &mut logged,
                last_import: &mut last_import,
                thread_id_cache: cache,
                tls_base_cache: tls_cache,
            };
            let mut state = SvcState::default();
            state.regs[0] = if index == 3 { 3 } else { BASE + 0x100 };
            state.regs[1] = 0x55;
            let outcome = match dispatcher.dispatch(index, &mut state, &mut mem) {
                Ok(outcome) => outcome,
                Err(_) => panic!("dispatch ended the fiber"),
            };
            (outcome, state.regs[0])
        };
        let dispatches = |host: &Arc<Mutex<MockHost>>| {
            host.lock().unwrap_or_else(|e| e.into_inner()).dispatches
        };
        // Uncached, the thread-id read crosses and fills the cache.
        let (outcome, ret) = run(&mut cache, &mut tls_cache, 0);
        assert!(matches!(outcome, SvcOutcome::Continue));
        assert_eq!(ret, 0x1111);
        assert_eq!(cache, Some(0x1111));
        assert_eq!(dispatches(&host), 1);
        // A Continue host call retains it, and a fast Continue
        // leaves it: the next thread-id read is fast, no crossing.
        run(&mut cache, &mut tls_cache, 1);
        assert_eq!(cache, Some(0x1111), "Continue host call retains");
        run(&mut cache, &mut tls_cache, 2);
        assert_eq!(cache, Some(0x1111), "fast Continue retains");
        let (_, ret) = run(&mut cache, &mut tls_cache, 0);
        assert_eq!(ret, 0x1111);
        assert_eq!(dispatches(&host), 2, "thread-id read took the fast form");
        // The TLS base rides the same cache discipline: the
        // first query crosses and fills it, the next is fast.
        let (_, ret) = run(&mut cache, &mut tls_cache, 3);
        assert_eq!(ret, 0x800c);
        assert_eq!(tls_cache, Some(0x8000));
        assert_eq!(dispatches(&host), 3);
        let (_, ret) = run(&mut cache, &mut tls_cache, 3);
        assert_eq!(ret, 0x800c);
        assert_eq!(dispatches(&host), 3, "TLS read took the fast form");
        // Block drops it: the fiber mapping may have moved while
        // parked, so the next read crosses and answers the new id.
        host.lock().unwrap_or_else(|e| e.into_inner()).script = Script::Block;
        host.lock().unwrap_or_else(|e| e.into_inner()).thread_id = 0x2222;
        let (outcome, _) = run(&mut cache, &mut tls_cache, 1);
        assert!(matches!(outcome, SvcOutcome::Block));
        assert_eq!(cache, None, "Block drops");
        assert_eq!(tls_cache, None, "Block drops the TLS base too");
        let (_, ret) = run(&mut cache, &mut tls_cache, 0);
        assert_eq!(ret, 0x2222, "fiber switch answered with the new id");
        assert_eq!(cache, Some(0x2222));
        // Flip and Reschedule drop it the same way.
        for script in [Script::Flip, Script::Reschedule] {
            host.lock().unwrap_or_else(|e| e.into_inner()).script = script;
            run(&mut cache, &mut tls_cache, 1);
            assert_eq!(cache, None, "{script:?} drops");
            run(&mut cache, &mut tls_cache, 0);
            assert_eq!(cache, Some(0x2222), "refilled after {script:?}");
        }
        // The resume boundary clears it in `resume` itself; the
        // assignment there is the same drop, and an uncached read
        // after it crosses again.
        cache = None;
        let before = dispatches(&host);
        let (_, ret) = run(&mut cache, &mut tls_cache, 0);
        assert_eq!(ret, 0x2222);
        assert_eq!(dispatches(&host), before + 1, "resume drop crossed again");
    }

    /// The fast-import globals are process-wide, not per-thread:
    /// a clock or adopted context one thread's host dispatch
    /// publishes is the value another thread's fast form answers,
    /// with no crossing and no resume boundary in between. A
    /// per-thread cache answers the stale clock (or crosses for
    /// the context) here, which is the baton assumption SMP
    /// cannot keep.
    #[test]
    fn fast_globals_published_by_one_thread_serve_another() {
        struct MockHost {
            clock: u64,
            context: u32,
            dispatches: u32,
        }
        impl ImportDispatch for MockHost {
            fn dispatch(
                &mut self,
                _index: u32,
                regs: &mut [u32; 16],
                _vfp: &mut [u32; 16],
                _mem: &mut dyn RuntimeMemory,
                _base: u32,
            ) -> SvcOutcome {
                self.dispatches += 1;
                regs[0] = self.clock as u32;
                SvcOutcome::Continue
            }
            fn gxm_context(&self) -> u32 {
                self.context
            }
            fn fast_clock_us(&self) -> Option<u64> {
                Some(self.clock)
            }
        }
        const BASE: u32 = 0x1000_0000;
        const CTX: u32 = BASE + 0x4000;
        let host = Arc::new(Mutex::new(MockHost {
            clock: 111,
            context: CTX,
            dispatches: 0,
        }));
        let dirty = Arc::new(DirtyTracker::new(0x1_0000));
        let shared = Shared {
            host: host.clone(),
            externs: TrapMap::default(),
            redirects: TrapMap::default(),
            // 0: fast clock, 1: host-only, 2: fast scalar store
            // into the adopted context.
            fast_imports: vec![
                Some(FastImport::ClockLow),
                None,
                Some(FastImport::Scalar { offset: 0x40 }),
            ],
            inline_imports: AtomicBool::new(true),
            thumb_entries: false,
            backend_pool: Mutex::new(Vec::new()),
            monitor: Monitor::new(16).expect("monitor"),
            quantum_ticks: 0,
            code_cache_size: 0,
            spawn_count: AtomicU64::new(0),
            import_count: AtomicU64::new(0),
            first_run_logged: AtomicBool::new(false),
            first_exit_logged: AtomicBool::new(false),
            fast_globals: FastGlobals::default(),
            memory: SharedMemory {
                base: BASE,
                mem_len: 0x1_0000,
                code_pages: vec![AtomicU64::new(0)].into(),
                fetched: Arc::new(FetchedCode::default()),
                page_table: None,
                stamp_map: Arc::new(EngineStampMap(dirty.clone())),
                dirty,
                handles: Arc::new(Mutex::new(Vec::new())),
                stats: Arc::new(GuestStats::default()),
                mem: Arc::new(SharedGuestMem::zeroed(0x1_0000)),
            },
        };
        let mut mem = vec![0u8; 0x1_0000];
        // Two dispatchers over one Shared: two guest threads.
        let run = |thid: i32, index: u32, r0: u32, r1: u32, mem: &mut [u8]| {
            let mut logged = false;
            let mut last_import = None;
            let mut thread_id_cache = None;
            let mut tls_base_cache = None;
            let mut dispatcher = ImportDispatcher {
                shared: &shared,
                thid,
                seeded_tp: 0,
                tp_change_logged: &mut logged,
                last_import: &mut last_import,
                thread_id_cache: &mut thread_id_cache,
                tls_base_cache: &mut tls_base_cache,
            };
            let mut state = SvcState::default();
            state.regs[0] = r0;
            state.regs[1] = r1;
            let outcome = match dispatcher.dispatch(index, &mut state, mem) {
                Ok(outcome) => outcome,
                Err(_) => panic!("dispatch ended the fiber"),
            };
            assert!(matches!(outcome, SvcOutcome::Continue));
            state.regs[0]
        };
        let dispatches =
            |host: &Arc<Mutex<MockHost>>| host.lock().unwrap_or_else(|e| e.into_inner()).dispatches;
        // Thread A crosses once; that dispatch publishes the
        // clock and the adopted context.
        assert_eq!(run(7, 1, 0, 0, &mut mem), 111);
        assert_eq!(dispatches(&host), 1);
        // Thread B, never resumed since, answers both fast forms
        // from the publication: no crossing.
        assert_eq!(run(8, 0, 0, 0, &mut mem), 111, "B reads A's clock");
        assert_eq!(run(8, 2, CTX, 0x5eed, &mut mem), 0);
        assert_eq!(dispatches(&host), 1, "B crossed for a published global");
        let word = u32::from_le_bytes(mem[0x4040..0x4044].try_into().unwrap());
        assert_eq!(word, 0x5eed, "scalar landed in the adopted context");
        // B's host dispatch moves the clock; A's next fast read
        // answers the new value, not the one A published.
        host.lock().unwrap_or_else(|e| e.into_inner()).clock = 222;
        run(8, 1, 0, 0, &mut mem);
        assert_eq!(run(7, 0, 0, 0, &mut mem), 222, "A reads B's clock");
        assert_eq!(dispatches(&host), 2, "A crossed for a published global");
        // The resume boundary still invalidates the clock: the
        // scheduler may have charged it outside any dispatch, so
        // the first clock read after a resume crosses to refill.
        shared.fast_globals.invalidate_clock();
        assert_eq!(run(7, 0, 0, 0, &mut mem), 222);
        assert_eq!(dispatches(&host), 3, "resume-invalidated clock crossed");
        assert_eq!(run(7, 0, 0, 0, &mut mem), 222);
        assert_eq!(dispatches(&host), 3, "refilled clock is fast again");
    }

    /// The published clock is one atomic word, so a snapshot
    /// under SMP reads a value-and-validity pair that was
    /// published together, never a validity from one publish
    /// over a value from another (or an invalidation). Zero
    /// is a real clock and stays distinct from unpublished;
    /// the one unencodable value falls back whole.
    #[test]
    fn fast_globals_clock_publishes_atomically() {
        struct MockHost {
            clock: Option<u64>,
        }
        impl ImportDispatch for MockHost {
            fn dispatch(
                &mut self,
                _index: u32,
                _regs: &mut [u32; 16],
                _vfp: &mut [u32; 16],
                _mem: &mut dyn RuntimeMemory,
                _base: u32,
            ) -> SvcOutcome {
                SvcOutcome::Continue
            }
            fn fast_clock_us(&self) -> Option<u64> {
                self.clock
            }
        }
        let globals = FastGlobals::default();
        assert_eq!(globals.snapshot().1, None, "unpublished");
        for (published, expected) in [
            (Some(0), Some(0)),
            (Some(111), Some(111)),
            (Some(u64::MAX - 1), Some(u64::MAX - 1)),
            (Some(u64::MAX), None),
            (None, None),
            (Some(222), Some(222)),
        ] {
            globals.publish(&MockHost { clock: published });
            assert_eq!(globals.snapshot().1, expected, "publish {published:?}");
        }
        globals.invalidate_clock();
        assert_eq!(globals.snapshot().1, None, "invalidated");
    }

    /// Old against new pricing for the globals traffic every
    /// host-path import pays: one snapshot plus one publish of
    /// unchanged values. Run in release:
    /// `cargo test --release -p vitars-dynarmic --lib fast_globals_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "bench"]
    fn fast_globals_bench() {
        struct MockHost;
        impl ImportDispatch for MockHost {
            fn dispatch(
                &mut self,
                _index: u32,
                _regs: &mut [u32; 16],
                _vfp: &mut [u32; 16],
                _mem: &mut dyn RuntimeMemory,
                _base: u32,
            ) -> SvcOutcome {
                SvcOutcome::Continue
            }
            fn gxm_context(&self) -> u32 {
                0x8100_4000
            }
            fn fast_clock_us(&self) -> Option<u64> {
                Some(123_456_789)
            }
            fn sa_bank(&self) -> u32 {
                0x8100_8000
            }
            fn mutex_table(&self) -> u32 {
                0x8100_c000
            }
        }
        const ITERS: u32 = 5_000_000;
        let globals = FastGlobals::default();
        globals.publish(&MockHost);
        for _ in 0..10_000 {
            std::hint::black_box(globals.snapshot());
            globals.publish(&MockHost);
        }
        let start = std::time::Instant::now();
        for _ in 0..ITERS {
            std::hint::black_box(globals.snapshot());
            globals.publish(&MockHost);
        }
        let elapsed = start.elapsed();
        println!(
            "fast_globals snapshot+publish unchanged: {:?} for {ITERS} ({:.1} ns/pair)",
            elapsed,
            elapsed.as_nanos() as f64 / f64::from(ITERS)
        );
    }
}
