//! What decides whether a `sceKernelDelayThread(0)` yield has anyone to give the CPU to: the
//! waiting-peer count at the pick, the run of yields elided since, and the host-mirror word
//! that lets the inlined yield answer the same question without a host call.
//!
//! [`YieldElision`] owns that state, PER THREAD: under parallel resumes several threads are
//! mid-resume at once, and one shared count overwritten at every pick answers one thread's
//! yield with another thread's pick. The mirror words stay single because the mirror's
//! contract is one live thread - a parallel loop with a mirror block falls back to the
//! baton - so they describe whichever thread the baton picked last, as they always did.
//! `VitaState` (`state_clock.rs`) supplies the one input it cannot see - whether this slice
//! has woken or spawned anything - and keeps the knob and the counters; see
//! `VitaState::yield_would_repick_this_thread` for why the answer is exact.

/// One thread's yield state since its last pick.
#[derive(Default)]
struct ThreadYield {
    /// How many OTHER threads were left WAITING for a core at the
    /// pick that resumed this one: runnable peers that neither
    /// already run beside it nor take a free core beside it.
    waiting_others: usize,
    /// Consecutive yields elided since this thread was last picked - bounded by
    /// `VitaState::ELIDE_RUN_CAP`.
    elided_run: u32,
}

/// See the module docs.
#[derive(Default)]
pub(super) struct YieldElision {
    /// Per-thread state by thid, a short list scanned linearly:
    /// the live set is a dozen threads, and this is read at every
    /// pick. A thread with no entry was never picked (or has
    /// ended and been forgotten): it reads as alone with no
    /// elided run, the old single state's default.
    per_thread: Vec<(i32, ThreadYield)>,
    /// Guest address of the host-mirror block, once the scheduler has one - see
    /// `VitaState::publish_yield_free_change` for the one word the host writes there between
    /// resumes.
    mirror_base: Option<u32>,
    /// Whether the mirror's `SLOT_YIELD_FREE` word was published as 1 at the last refresh and
    /// has not been cleared since.
    published: bool,
}

impl YieldElision {
    /// A pick of `thid`: record its waiting set's size; a real suspend ends its elided run.
    /// No other thread's state moves.
    #[inline]
    pub(super) fn note_pick(&mut self, thid: i32, waiting_others: usize) {
        let entry = self.entry(thid);
        entry.waiting_others = waiting_others;
        entry.elided_run = 0;
    }

    /// A host call by `thid` made another thread runnable.
    #[inline]
    pub(super) fn note_woken(&mut self, thid: i32) {
        let entry = self.entry(thid);
        entry.waiting_others = entry.waiting_others.saturating_add(1);
    }

    /// Whether nobody was waiting at `thid`'s pick and nothing has been woken since.
    #[inline]
    pub(super) fn alone(&self, thid: i32) -> bool {
        self.per_thread
            .iter()
            .find(|(id, _)| *id == thid)
            .is_none_or(|(_, t)| t.waiting_others == 0)
    }

    #[inline]
    pub(super) fn elided_run(&self, thid: i32) -> u32 {
        self.per_thread
            .iter()
            .find(|(id, _)| *id == thid)
            .map_or(0, |(_, t)| t.elided_run)
    }

    /// Take one more of `thid`'s yields as elided, unless its run is at `cap` - which
    /// resets it and says the yield must really suspend.
    #[inline]
    pub(super) fn elide_within(&mut self, thid: i32, cap: u32) -> bool {
        let entry = self.entry(thid);
        if entry.elided_run >= cap {
            entry.elided_run = 0;
            return false;
        }
        entry.elided_run += 1;
        true
    }

    /// `thid` ended: drop its state, so a title spawning threads
    /// without end does not grow the list without end, and a reused
    /// id starts from the default rather than a dead thread's run.
    #[inline]
    pub(super) fn forget(&mut self, thid: i32) {
        self.per_thread.retain(|(id, _)| *id != thid);
    }

    fn entry(&mut self, thid: i32) -> &mut ThreadYield {
        if let Some(at) = self.per_thread.iter().position(|(id, _)| *id == thid) {
            return &mut self.per_thread[at].1;
        }
        self.per_thread.push((thid, ThreadYield::default()));
        &mut self.per_thread.last_mut().expect("just pushed").1
    }

    #[inline]
    pub(super) fn mirror_base(&self) -> Option<u32> {
        self.mirror_base
    }

    #[inline]
    pub(super) fn set_mirror_base(&mut self, addr: u32) {
        self.mirror_base = Some(addr);
    }

    #[inline]
    pub(super) fn published(&self) -> bool {
        self.published
    }

    #[inline]
    pub(super) fn set_published(&mut self, free: bool) {
        self.published = free;
    }
}
