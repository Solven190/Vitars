//! The key-slot layout behind `sceKernelGetTLSAddr`: callers index it like an array.
use super::*;
use crate::world::DeterministicWorld;

fn state() -> VitaState {
    VitaState::new(0x1000, 0x10000, Box::new(DeterministicWorld::default()))
}

/// Consecutive keys are consecutive words of ONE per-thread array: a caller that keeps a
/// struct in adjacent keys reads its own fields, not whatever was allocated next.
#[test]
fn consecutive_keys_are_consecutive_words_of_one_array_per_thread() {
    let mut st = state();
    let a = st.tls_addr_of(0x40, 0x8c).unwrap();
    assert_eq!(st.tls_addr_of(0x40, 0x8d), Some(a + 4));
    assert_eq!(st.tls_addr_of(0x40, 0x8e), Some(a + 8));
    assert_eq!(
        st.tls_addr_of(0x40, 0),
        Some(a - 0x8c * 4),
        "key 0 is the array base"
    );
    assert_eq!(st.tls_addr_of(0x40, 0x8c), Some(a), "stable across calls");
    let other = st.create_thread(0x2000, 0x1000, 0x8e, 0, 0);
    let b = st.tls_addr_of(other, 0x8c).unwrap();
    assert_ne!(a, b, "each thread has its own array");
    assert!(
        b.abs_diff(a) >= (TLS_KEY_MAX + 1) * 4,
        "the arrays do not overlap"
    );
}

/// The last key has a slot; the one past it is refused rather than handed memory nobody owns.
#[test]
fn a_key_past_the_last_slot_is_refused() {
    let mut st = state();
    assert!(st.tls_addr_of(0x40, TLS_KEY_MAX).is_some());
    assert_eq!(st.tls_addr_of(0x40, TLS_KEY_MAX + 1), None);
}

/// A thid naming no thread gets no slot array, rather than fresh storage for a
/// dead or invented id.
#[test]
fn a_nonexistent_thread_is_refused() {
    let mut st = state();
    assert_eq!(st.tls_addr_of(0x7777, 0), None);
    assert!(st.tls_addr_of(0x40, 0).is_some(), "the main thread exists");
}

/// Forgetting a thread drops its slot array too, so a reused id does not
/// inherit the previous thread's slot values.
#[test]
fn forgetting_a_thread_drops_its_slots() {
    let mut st = state();
    let a = st.tls_addr_of(0x40, 0).unwrap();
    st.tls.forget_thread(0x40);
    let b = st.tls_addr_of(0x40, 0).unwrap();
    assert_ne!(a, b, "a fresh array, not the forgotten one");
}

/// A template whose init image is larger than its block is clamped to the
/// block, and blocks are 16-byte aligned.
#[test]
fn template_filesz_is_clamped_and_blocks_are_aligned() {
    let mut st = state();
    st.set_tls_template((0x2000, 0x100, 0x40));
    assert_eq!(st.tls_init_image(), (0x2000, 0x40));
    let base = st.ensure_tls_block(0x40);
    assert_ne!(base, 0);
    assert_eq!(base % 16, 0);
}

/// A seed range that wraps or starts at NULL is dropped, not copied from
/// outside guest memory; the block itself is still allocated.
#[test]
fn template_seed_range_must_be_a_guest_range() {
    let mut st = state();
    st.set_tls_template((0xffff_ffc0, 0x40, 0x40));
    assert_eq!(st.tls_init_image().1, 0, "wrapping seed dropped");
    st.set_tls_template((0, 0x40, 0x40));
    assert_eq!(st.tls_init_image().1, 0, "NULL seed dropped");
    assert_ne!(st.ensure_tls_block(0x40), 0, "block still allocated");
}

/// An allocation failure is not cached: the next request retries instead of
/// pinning the thread pointer at NULL for the whole run.
#[test]
fn block_allocation_failure_is_not_cached() {
    let mut tls = super::tls::ThreadLocalStorage::default();
    tls.set_template((0x2000, 0x10, 0x40));
    assert_eq!(tls.block(0x40, |_, _| 0), 0, "arena refused");
    assert_eq!(tls.block(0x40, |_, _| 0x3000), 0x3000, "retry is served");
    assert_eq!(tls.block(0x40, |_, _| 0), 0x3000, "success is cached");
}
