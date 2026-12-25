//! Charging a texture miss to its reason, and the
//! evicted ring the charge reads.
//!
//! The ring remembers lately evicted `(key, decode
//! identity)` pairs so a miss can tell an eviction - or
//! the same decode re-keyed - from genuinely new
//! contents. Insert records each eviction here, the
//! planner's miss charges against it once, and drain
//! forgets it whole. Kept apart from the retention
//! that evicts.

use super::super::*;

impl<T> TextureCache<T> {
    /// Charge one planner miss to its reason; see
    /// [`TextureMissReasons`]. Called once per counted
    /// miss, never on a speculative lookup.
    pub(in super::super) fn note_miss(&mut self, key: TextureCacheKey, source: &Texels) {
        let decode_id = source.decode_id();
        // The same decode evicted under another key: known
        // contents re-keyed by a sampler or upload-spelling
        // change, not a never-seen texture. Charged against
        // that eviction, once, like the exact case below -
        // reading it as new hides key instability behind
        // genuine streaming, which is how a chain of 94
        // misses could read all-new beside 93 evictions.
        let rekeyed = (decode_id != 0)
            .then(|| {
                self.evicted_unread
                    .keys()
                    .find(|&&(known, id)| id == decode_id && known != key)
                    .copied()
            })
            .flatten();
        if let Some(evicted_id) = rekeyed {
            settle_count(&mut self.evicted_unread, &evicted_id);
            *self.evicted_read.entry(evicted_id).or_default() += 1;
            self.miss_reasons.key_changed += 1;
        } else if decode_id != 0 && self.evicted_unread.contains_key(&(key, decode_id)) {
            // Counted once per eviction: the re-upload
            // retains it again, so a second charge would
            // blame the same eviction twice. The ring
            // entry stays for the ring's own bound; the
            // read count is what its eventual drop
            // settles.
            settle_count(&mut self.evicted_unread, &(key, decode_id));
            *self.evicted_read.entry((key, decode_id)).or_default() += 1;
            self.miss_reasons.evicted += 1;
        } else if self.index.contains_key(&key) {
            self.miss_reasons.content_changed += 1;
        } else if self.identities.contains_key(&key.identity) {
            self.miss_reasons.key_changed += 1;
        } else {
            self.miss_reasons.never_seen += 1;
        }
    }

    /// Miss reasons so far; see [`TextureMissReasons`].
    pub(in super::super) fn miss_reasons(&self) -> TextureMissReasons {
        self.miss_reasons
    }

    /// Record one cap eviction in the ring a later miss
    /// charges against. An identity-less decode records
    /// nothing: no later miss could name it.
    pub(in super::super) fn note_evicted(&mut self, key: TextureCacheKey, decode_id: u64) {
        if decode_id != 0 {
            let evicted_id = (key, decode_id);
            self.evicted_ring.push_back(evicted_id);
            *self.evicted_unread.entry(evicted_id).or_default() += 1;
            while self.evicted_ring.len() > EVICTED_RING_CAP {
                let dropped = self
                    .evicted_ring
                    .pop_front()
                    .expect("the ring is over its cap, so not empty");
                // A charged entry's drop settles the
                // read count; an uncharged one is
                // forgotten and settles the unread.
                if self.evicted_read.contains_key(&dropped) {
                    settle_count(&mut self.evicted_read, &dropped);
                } else {
                    settle_count(&mut self.evicted_unread, &dropped);
                }
            }
        }
    }

    /// Forget every recorded eviction, charged or not:
    /// the cache drains whole and no miss after it may
    /// charge against an eviction from before.
    pub(in super::super) fn forget_evicted(&mut self) {
        self.evicted_ring.clear();
        self.evicted_unread.clear();
        self.evicted_read.clear();
    }
}
