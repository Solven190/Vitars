//! Why a planned texture missed the retained cache:
//! the cumulative reasons, the evicted ring bound and
//! the counted-map settling both share.

/// Why a planned texture missed, cumulative. The miss
/// count alone cannot split a working set thrashing past
/// the cap from genuinely new contents, a shape change
/// re-keying the same texture, or contents changing
/// under a held key, and each wants a different fix.
#[derive(Clone, Copy, Default)]
pub(in super::super) struct TextureMissReasons {
    /// This key and decode were retained and the cap
    /// evicted them: the thrash count.
    pub(in super::super) evicted: u64,
    /// The key is retained with other contents.
    pub(in super::super) content_changed: u64,
    /// The identity is retained under another shape.
    pub(in super::super) key_changed: u64,
    /// Nothing like it was retained or evicted lately.
    pub(in super::super) never_seen: u64,
}

impl TextureMissReasons {
    pub(in super::super) fn since(self, earlier: Self) -> Self {
        Self {
            evicted: self.evicted - earlier.evicted,
            content_changed: self.content_changed - earlier.content_changed,
            key_changed: self.key_changed - earlier.key_changed,
            never_seen: self.never_seen - earlier.never_seen,
        }
    }
}

/// Evicted identities remembered for
/// [`TextureMissReasons::evicted`]. Bounded by dropping
/// the oldest: forgetting one under-counts thrash and
/// nothing else.
pub(in super::super) const EVICTED_RING_CAP: usize = 4096;

/// Drop one from a counted map, removing the key at
/// zero so presence alone stays the fact. A missing key
/// settles nothing: the counts are bookkeeping, and a
/// drifted one must not take the cache down with it.
pub(in super::super) fn settle_count<K: std::hash::Hash + Eq>(
    counts: &mut vitars_platform::fasthash::FxHashMap<K, usize>,
    key: &K,
) {
    if let Some(count) = counts.get_mut(key) {
        *count -= 1;
        if *count == 0 {
            counts.remove(key);
        }
    }
}
