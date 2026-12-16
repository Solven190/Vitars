//! The HOST MIRROR block: the few system values published into guest memory before
//! every resume, so host and engine consumers read them without a host call.
//!
//! # What may live here, and what may not
//! A value qualifies only if it **cannot change while guest code is running**. That is
//! not a statement about how often it changes - it is a statement about *when*. The
//! virtual clock qualifies because it advances in exactly three places, all of them in
//! the scheduler with no guest thread live: a quantum charge, a display flip, and the
//! idle path ([`VitaState::charge_cpu_quantum`], [`VitaState::advance_time_frame`],
//! [`VitaState::advance_time_to`]). So a word refreshed before every resume is not an
//! approximation of the call - it is the answer the call would have given, and it stays
//! that answer for as long as the guest can observe it.
//!
//! A value that a HOST CALL can change does NOT qualify, even if calls are rare: the
//! guest can make that call and then read the mirror within the same slice.
//!
//! # Why this exists
//! `sceDisplayGetVcount` is an ordinary vblank wait's inner loop
//! (`do { v = sceDisplayGetVcount(); } while (v == last);`), and on a real title that
//! is ~12,300 of the ~14,800 host calls a frame. Publishing the counter here lets a
//! consumer answer it from the block instead of crossing to the host each time.
//!
//! # The contract, which is not optional
//! [`snapshot`] must be written into the block before guest code resumes. The
//! scheduler does that at its one resume point; a host that does not is rejected when
//! the run is stood up rather than left to serve a frozen clock (which presents as a
//! livelocked vblank spin thousands of frames from the cause).

use crate::host_calls::VitaState;

/// Slot 0: `sceDisplayGetVcount`.
pub const SLOT_VCOUNT: u32 = 0;

/// Slots 1-2: the virtual process clock in microseconds, low word then high word.
///
/// TWO CONTIGUOUS slots, and pair readers depend on that adjacency - they read
/// `mirror[slot]` and `mirror[slot + 1]` with one base address. Inserting a slot between
/// them would compile and would serve a clock whose high word is something else entirely.
///
/// This backs the whole `sceKernelGetProcessTime` family, which after the vblank counter
/// is the most-called host function a real title makes: 56,287 calls in one profile
/// window. All three spellings are the same pure function of the clock and differ only in
/// where they put it - through a pointer, in the r0/r1 return pair, or truncated to r0.
pub const SLOT_CLOCK_LO: u32 = 1;
pub const SLOT_CLOCK_HI: u32 = 2;

/// Slot 3: the SceUID of the thread that is about to run.
///
/// Not a value any host call returns - it is the one fact a lightweight-mutex fast
/// path needs that is NOT in the guest's work area. The work area says who owns the
/// mutex; only the host knows who is asking.
///
/// It qualifies for the block on the same terms as the clock, and the terms are the point:
/// the current thread changes only when the scheduler switches, which happens with no
/// guest thread live. What makes that true is [`crate::sched::SchedCore::pick_next`]
/// setting it as part of choosing a thread, BEFORE the block is refreshed - if it were
/// only set at each host-call dispatch, as it once was, a resumed thread would read the
/// PREVIOUS thread's id right up until its first host call, and take every uncontended
/// mutex in somebody else's name.
pub const SLOT_CURRENT_THREAD: u32 = 3;

/// Slot 4: the id `sceKernelGetThreadId` reports.
///
/// Deliberately NOT [`SLOT_CURRENT_THREAD`], even though the two agree on almost every
/// thread. That slot is the SCHEDULER's `current` - the thread the baton is on - which is
/// what a lightweight mutex records as its owner. This one is what the guest is TOLD, and
/// for a thread running a fiber those differ on purpose: a fiber reports the thread that
/// ran it, because on hardware it executes on that thread. Folding the two into one slot
/// would make a mirrored `sceKernelGetThreadId` return a different id from the handler for
/// exactly the threads a job system keys its per-worker state off.
///
/// # Why it may live in the block at all
/// The mirror contract is that a slot changes only while no guest code is running, and the
/// refresh in [`crate::sched::SchedCore::pick_next`] is what makes that true for the
/// scheduler's `current`. The fiber mapping needs its own argument, because a host call CAN
/// move it mid-resume: `sceFiberSwitch` clears the running fiber's `runner`, which changes
/// what `logical_thread` answers for the CALLING thread.
///
/// That is not observable, and the reason is the baton. Every call that moves the mapping -
/// switch, return-to-thread, run - hands the baton to another thread and BLOCKS the caller,
/// so the calling thread executes no further guest instruction on that resume. It reads the
/// slot again only after a `pick_next` that refreshed it. A call that does not block
/// (`sceFiberRun`, which sets the RUNNEE's `runner`) does not touch the caller's own mapping.
///
/// This one is the reason a NEW slot was cheaper than widening the old one: the argument
/// above applies to the fiber mapping and not to anything else in the block.
pub const SLOT_THREAD_ID: u32 = 4;

/// Slot 5: the guest address of the fallback SA bank (`VitaState::sa_bank`).
///
/// The one slot that is not a value the guest is asking for - it is an ADDRESS
/// `sceGxmSetUniformDataF` handling needs, and the reason the block is where it lives is
/// that that call takes no context pointer. Its five arguments are a buffer, a parameter
/// record, two counts and a source; none of them names the engine's own bank.
///
/// # Why it satisfies the contract above
/// Trivially, and by construction rather than by argument: [`VitaState::set_alloc_base`]
/// places the bank before a single guest instruction runs, and nothing moves it afterwards.
/// A constant is a value that cannot change while guest code is running.
///
/// A zero here means the arena could not place a bank; the handler then does nothing,
/// because the bank is the only home there is.
pub const SLOT_SA_BANK: u32 = 5;

/// Slot 6: how many more times this thread may read [`SLOT_VCOUNT`] before it is parked
/// on the vblank it is obviously waiting for.
///
/// The one slot the guest never reads as a VALUE - a vblank-spin consumer decrements it
/// and parks the thread when it hits zero. It is in the block because the
/// block is refreshed at exactly the right moment: once per resume, with no guest thread
/// live. That is what makes the count mean "reads since this thread was scheduled", which
/// is the count the proof needs - the mirror cannot change while guest code runs, so a
/// thread that has taken [`SPIN_BUDGET`] reads of it inside one resume has read the same
/// word every time and can only be spinning.
///
/// It qualifies for the block on the same terms as everything else here, trivially: only
/// the host writes it, and only between resumes.
pub const SLOT_SPIN_BUDGET: u32 = 6;

/// Slots 7-8 are the RTC tick pair; slot 9 is the EXCLUSIVE MONITOR.
///
/// # The monitor, and why one shared word is a per-thread monitor
/// `LDREX` records the address it loaded from here; `STREX` stores only if the word still
/// holds its address, and reports failure (1) otherwise, which is what makes the guest's own
/// retry loop reachable. Hardware clears the LOCAL monitor on a context switch (the kernel
/// executes `CLREX`), and this block is rewritten before EVERY resume - so the host clearing
/// this slot in [`snapshot`] IS that `CLREX`, and a record can only ever belong to the thread
/// currently running. One word is enough for the same reason the rest of the block is: only
/// one guest thread runs at a time, and the word cannot survive the switch away from it.
///
/// Without this, `STREX` always succeeded: two threads that both read a free lock word could
/// both claim it, and the guest's `BNE` retry after the store was provably dead code. That is
/// not a rare race - it is how a title's own compare-and-swap spinlock is built.
pub const SLOT_EXCL: u32 = 9;

/// Reads of the vblank counter, inside ONE resume, that mean "spinning".
///
/// Generous on purpose. A real spin takes hundreds of thousands - it runs until the clock
/// its own fuel drags forward reaches the next vblank - so the budget costs it nothing,
/// while a caller that reads the counter a handful of times per frame (checking for a
/// dropped frame, timestamping) can never reach it and is never parked.
pub const SPIN_BUDGET: u32 = 1024;

/// Slots 7-8: the guest's WALL clock as `sceRtcGetCurrentTick` reports it - microseconds
/// since 0001-01-01 - low word then high word.
///
/// TWO CONTIGUOUS slots, for the same reason [`SLOT_CLOCK_LO`] and [`SLOT_CLOCK_HI`] are:
/// pair readers take `mirror[slot]` and `mirror[slot + 1]` off one base.
///
/// # Why a SECOND clock pair rather than the process clock's
/// They are different clocks. The process clock counts from process start; this one counts
/// from the SceRtc epoch, and the offset between them is a constant a title is free to
/// subtract, format or compare against a save-game stamp. Folding them would make
/// `sceRtcGetCurrentTick` report the process clock, which reads as a game that thinks it is
/// in the year 1.
///
/// # Why it may live in the block
/// Under the preemptive scheduler it is `GUEST_WALL_EPOCH_US + virtual_us`
/// ([`VitaState::guest_wall_us`]) - a pure function of the virtual clock, which advances only
/// in the scheduler with no guest thread live. That is the same argument [`SLOT_CLOCK_LO`]
/// rests on. Under the SINGLE-THREAD bring-up model it is the host's own wall clock, which
/// moves whenever it likes, so the handler answers there rather than the block serving a
/// value the contract does not cover.
///
/// # What it is worth
/// MEASURED on a fighting title's opening MOVIE: `sceRtcGetCurrentTick` is **1,094,210 calls
/// over 800 frames - 1,368 a frame, from a SINGLE call site** (a timed wait polling the tick
/// until its event flag fires), and it is the largest single host-call item of that phase by
/// a factor of seven. At the ~20 us a crossing costs on the user's phone that is most of the
/// movie's 45.8 ms frame [[vitaslop-the-movie-phase-is-a-mutex-storm]].
pub const SLOT_RTC_LO: u32 = 7;
pub const SLOT_RTC_HI: u32 = 8;

/// First slot of the KERNEL MUTEX TABLE - `kmutex::ENTRIES` entries of four words each, laid
/// out by [`crate::vita::kmutex`].
///
/// It is in this block rather than in guest memory for one reason: the block is the only run of
/// words both engine-side consumers and the host can address without a crossing and that no
/// guest allocation can reach. It is not a mirror of anything - nothing refreshes it per
/// resume, and [`snapshot`] does not describe it. It is shared STATE, read and written
/// through the accessors in [`crate::vita::kmutex`].
///
/// It must sit ABOVE every mirrored slot: [`snapshot`] rewrites slots `0..SLOT_COUNT` before
/// every resume, so a table that started inside that range would have entry 0's `id` word
/// zeroed on every switch - the mutex that hashes there would silently lose its home
/// mid-run, and a later `claim` could hand the same entry to a second uid.
pub const SLOT_MUTEX_TABLE: u32 = 12;

/// How many slots the SCHEDULER writes - the mirrored values, which is everything up to the
/// mutex table. Refreshing further would clobber live lock state with a snapshot of nothing.
/// Slot 10: whether a `sceKernelDelayThread(<=1)` from the thread about to run has NOBODY
/// to yield to - the host's own elide predicate ([`VitaState::yield_would_repick_this_thread`])
/// as one word, so a delay-yield consumer can answer it without a crossing. Refreshed at
/// every resume like the rest of the block, AND cleared in
/// guest memory by the host on the first host call of the slice that wakes or spawns a
/// thread (`VitaState::publish_yield_free_change`) - that is what keeps a value a host call
/// CAN change inside the block's contract.
pub const SLOT_YIELD_FREE: u32 = 10;
/// Slot 11: how many yields this slice has elided so far - the host's `elided_run`, tested
/// against the same cap the handler applies. A
/// spin that waits on something outside the scheduler's reasoning therefore still gives the
/// loop back after the cap, exactly as it does through the handler.
pub const SLOT_ELIDE_RUN: u32 = 11;
pub const SLOT_COUNT: usize = 12;

/// Total slots the block must hold: the mirrored values plus the mutex table behind them.
pub const BLOCK_SLOTS: u32 = SLOT_MUTEX_TABLE + super::kmutex::SLOTS;

/// The table may not start inside the region [`snapshot`] rewrites. Compile-time, because the
/// symptom of getting it wrong is a mutex that loses its state on a thread switch - a hang far
/// from here, with nothing at the crash site to name this line.
const _: () = assert!(SLOT_MUTEX_TABLE as usize >= SLOT_COUNT);

/// The current value of every mirror slot, in slot order.
///
/// The single definition of what the block holds. Each entry must be computed by the
/// SAME function its host handler calls, so the block and the handler cannot drift;
/// `mirror_matches_its_handlers` holds them to that.
pub fn snapshot(st: &VitaState) -> [u32; SLOT_COUNT] {
    let now = st.now_us();
    let rtc = st.guest_wall_tick();
    [
        super::display::vcount(st),
        now as u32,
        (now >> 32) as u32,
        st.current_thread() as u32,
        super::libkernel::thread_id(st) as u32,
        st.sa_bank(),
        SPIN_BUDGET,
        rtc as u32,
        (rtc >> 32) as u32,
        // The exclusive monitor, cleared on every resume - see `SLOT_EXCL`. Zero is "no
        // record": a guest address of 0 is not one any `LDREX` can legitimately hold, since
        // the guest image starts far above it.
        0,
        st.yield_free_word(),
        st.elided_run_word(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::REG_COUNT;
    use crate::nid::display as d;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};

    /// A state whose clock is at `us`.
    fn state_at(us: u64) -> VitaState {
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        st.advance_time_to(us);
        st
    }

    /// The r0 the guest would see from the real host call, over `st`.
    fn handler_result(func_nid: u32, st: &mut VitaState) -> u32 {
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 4096];
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        super::super::dispatch(crate::nid::lib::SCE_DISPLAY_USER, func_nid, &mut ctx, st);
        regs[0]
    }

    /// The mirrored vcount must compute exactly what its host handler computes, so a
    /// consumer reading the block and a guest calling the host agree. The clock values
    /// below span a vblank boundary in both directions so an off-by-one in the division
    /// cannot pass.
    #[test]
    fn mirror_matches_its_handlers() {
        for us in [
            0,
            1,
            16_665,
            16_666,
            16_667,
            33_333,
            1_000_000,
            4_000_000_000,
        ] {
            let mut st = state_at(us);
            let words = snapshot(&st);
            assert_eq!(
                words[SLOT_VCOUNT as usize],
                handler_result(d::GET_VCOUNT, &mut st),
                "mirrored sceDisplayGetVcount disagrees with its handler at {us} us",
            );
        }
    }

    /// The same drift check for `sceKernelGetThreadId`, over the thread ids the scheduler
    /// actually sets rather than over the clock.
    ///
    /// It needs its own case because its slot is NOT the scheduler's `current`
    /// ([`SLOT_THREAD_ID`] says why), so "the block holds the current thread" is not enough:
    /// the two agree for a plain thread and are meant to differ for a fiber, and only
    /// comparing against the handler can tell a correct difference from a wrong one.
    #[test]
    fn the_mirrored_thread_id_matches_its_handler() {
        use crate::nid::libkernel as lk;
        let mut st = state_at(0);
        for thid in [0, 1, 7, 0x40010007u32 as i32, 1248] {
            st.set_current(thid);
            let words = snapshot(&st);
            assert_eq!(
                words[SLOT_THREAD_ID as usize],
                handler_result(lk::GET_THREAD_ID, &mut st),
                "mirrored sceKernelGetThreadId disagrees with its handler for thread {thid}",
            );
        }
    }

    /// Every slot the block declares is filled by [`snapshot`] and lies within it. A slot
    /// that no snapshot writes reads as a word that never changes, which for a clock is a
    /// spin that can never be satisfied.
    #[test]
    fn every_declared_slot_is_within_the_block() {
        assert_eq!(
            snapshot(&state_at(0)).len(),
            SLOT_COUNT,
            "snapshot fills every slot"
        );
        for slot in [
            SLOT_VCOUNT,
            SLOT_CLOCK_LO,
            SLOT_CLOCK_HI,
            SLOT_CURRENT_THREAD,
            SLOT_THREAD_ID,
            SLOT_SPIN_BUDGET,
            SLOT_YIELD_FREE,
            SLOT_ELIDE_RUN,
        ] {
            assert!(
                (slot as usize) < SLOT_COUNT,
                "slot {slot} is outside the block"
            );
        }
    }

    /// The clock's two slots must be ADJACENT, low first: pair readers take
    /// `mirror[slot]` and `mirror[slot + 1]` off one base, so separating them still
    /// compiles and serves a clock whose high word is whatever else landed next door.
    #[test]
    fn the_clock_slots_are_adjacent_and_ordered() {
        assert_eq!(
            SLOT_CLOCK_HI,
            SLOT_CLOCK_LO + 1,
            "the high word follows the low word"
        );
    }

    /// The whole `sceKernelGetProcessTime` family must read the same clock its handlers
    /// do, in the right halves. A swapped pair is a clock that runs about 4295 seconds
    /// per microsecond, which a title reads as enormous elapsed time - so it is not
    /// subtle, but nothing else in the system would attribute it here.
    #[test]
    fn the_clock_mirror_matches_its_handlers() {
        // Values that span the 32-bit boundary in both directions, so a high word that is
        // simply never written (or written from the low half) cannot pass.
        for us in [
            0u64,
            1,
            0xFFFF_FFFF,
            0x1_0000_0000,
            0x1_2345_6789,
            4_000_000_000,
        ] {
            let st = state_at(us);
            let words = snapshot(&st);
            let lo = words[SLOT_CLOCK_LO as usize];
            let hi = words[SLOT_CLOCK_HI as usize];
            assert_eq!(
                (u64::from(hi) << 32) | u64::from(lo),
                st.now_us(),
                "the mirrored pair must reassemble the clock at {us} us"
            );

            // The truncated spelling is the low word and nothing else.
            assert_eq!(lo, st.now_us() as u32, "the Low spelling truncates");
        }
    }

    /// The mirrored thread id must be the one the host would answer with, including for
    /// the MAIN thread, whose id is 0 by convention. Zero is the value an unwritten slot
    /// also reads as, so "the block is filled" and "the main thread is running" are
    /// indistinguishable by value - which is exactly why
    /// `every_declared_slot_is_within_the_block` and `SchedCore::new`'s refusal to start on
    /// an unfilled block both matter, and why nothing may spell "unowned" as thread 0.
    #[test]
    fn the_current_thread_is_mirrored_including_thread_zero() {
        let mut st = state_at(0);
        for thid in [0i32, 1, 7, -1, i32::MAX] {
            st.set_current(thid);
            assert_eq!(
                snapshot(&st)[SLOT_CURRENT_THREAD as usize],
                thid as u32,
                "the block must carry thread {thid} exactly as the host holds it"
            );
        }
    }

    /// ...and the host must CLEAR it on every refresh. That clearing is the `CLREX` a context
    /// switch performs on hardware, and it is what makes one shared word a per-thread monitor.
    #[test]
    fn every_refresh_clears_the_exclusive_monitor() {
        assert_eq!(
            snapshot(&state_at(12_345))[SLOT_EXCL as usize],
            0,
            "a resume must leave no exclusive record behind"
        );
    }
}
