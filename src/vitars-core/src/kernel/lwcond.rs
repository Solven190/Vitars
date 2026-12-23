//! The lightweight-cond state published in the guest's own WORK AREA.
//!
//! # Why the waiter count lives here
//! A cond signal with nobody parked is a bare `ret(0)`: the queue is
//! empty, nothing wakes, no memory changes. It is also half of a
//! producer poll loop (`lock; signalCond; unlock`) measured at some
//! 198 iterations a frame in one title's opening movie, so after the
//! mutex forms went fast it was the one crossing left in every
//! iteration. Answering it without the host needs the one fact the
//! handler would check - is anybody parked - where the fast form can
//! read it: [`off::WAITERS`], beside the identity stamp
//! `create_lw_cond` already lays down. The queue itself stays on the
//! host, exactly as the lightweight mutex's does ([`super::lwwork`]);
//! this word is its length, a projection for the fast form, never a
//! second home the host reads back.
//!
//! # The one direction it may be stale
//! The word may read HIGHER than the queue, never lower. A removal
//! with no guest memory reachable (a timed wait expiring in the
//! scheduler, a dead thread forgotten) leaves it standing, and the
//! next signal simply crosses to the host, which republishes the
//! exact count. A word reading zero over a parked waiter would lose
//! that wakeup whole, so every park publishes before the caller
//! suspends, and only a host signal, signal-to or delete - each
//! holding guest memory - republishes it down.

use crate::host_calls::GuestWords;

/// Byte offset of each word from the work-area pointer.
pub mod off {
    /// The work area's own address, stamped by `create_lw_cond` and
    /// cleared by delete: the identity a byte copy carries back to
    /// the canonical cond. The fast signal claims only the canonical
    /// area itself (`id == work`); a copy, an unknown area and a
    /// deleted cond all fall back to the host, whose answers for
    /// them differ.
    pub const ID: u32 = 0x00;
    /// How many threads the host has parked on this cond, as last
    /// published. Zero is the case a signal may serve itself; see
    /// the module docs for the direction it may be stale.
    pub const WAITERS: u32 = 0x04;
}

/// Publish the parked count into the work area. Called by every host
/// path that parks or releases a waiter while holding guest memory.
pub fn publish_waiters(w: &mut dyn GuestWords, work: u32, n: usize) {
    // SeqCst publication, before the bound mutex is released
    // on the park side: a signaler that then acquires that
    // mutex and SeqCst-loads this word cannot read zero over
    // this waiter (see `sync::lwcond_wait`).
    w.set_word_seqcst(work.wrapping_add(off::WAITERS), n as u32);
}

/// Forget the cond at `work` (`sceKernelDeleteLwCond`): clear the
/// identity stamp and the count, so a later signal on the area falls
/// back to the host's unknown-cond error instead of reading a live
/// stamp over a cond that no longer exists.
pub fn clear(w: &mut dyn GuestWords, work: u32) {
    w.set_word_seqcst(work.wrapping_add(off::WAITERS), 0);
    w.set_word_seqcst(work.wrapping_add(off::ID), 0);
}
