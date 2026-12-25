use super::*;

fn key(identity: u64) -> TextureCacheKey {
    TextureCacheKey {
        identity,
        width: 4,
        height: 4,
        format: 44,
        layers: 1,
        levels: 1,
    }
}

#[test]
fn lookup_verifies_the_bytes_not_the_key_alone() {
    // The sources stay held here, as the decode cache
    // holds them in a run: the entry keeps only a weak
    // handle, and the content compare reads through it.
    let mut cache = TextureCache::new(1024);
    let seven = Texels::ready(vec![7; 16]);
    let eight = Texels::ready(vec![8; 16]);
    assert!(
        cache
            .insert(key(1), 16, Some(seven.clone()), 16, "a")
            .is_empty()
    );
    assert_eq!(
        cache.lookup(key(1), &Texels::ready(vec![7; 16])),
        Some((&"a", 16))
    );
    // Same key, changed pixels: no hit, and the new
    // content is retained beside the old.
    assert_eq!(cache.lookup(key(1), &eight), None);
    assert!(
        cache
            .insert(key(1), 16, Some(eight.clone()), 16, "b")
            .is_empty()
    );
    assert_eq!(
        cache.lookup(key(1), &Texels::ready(vec![7; 16])),
        Some((&"a", 16))
    );
    assert_eq!(
        cache.lookup(key(1), &Texels::ready(vec![8; 16])),
        Some((&"b", 16))
    );
    // Same pixels under another shape: no hit.
    let mut other = key(1);
    other.levels = 3;
    assert_eq!(cache.lookup(other, &seven), None);
}

#[test]
fn a_dropped_source_still_hits_by_decode_identity() {
    let mut cache = TextureCache::new(1024);
    let first = Texels::lazy_with_id(51, || vec![7; 16]);
    assert!(cache.insert(key(1), 16, Some(first), 16, "a").is_empty());
    // The decode cache has since shed the CPU copy and
    // the bind rebuilt it: the identity alone hits,
    // unforced, because the entry pinned no bytes.
    let rebuilt = Texels::lazy_with_id(51, || panic!("identity hit forced a decode"));
    assert_eq!(cache.lookup(key(1), &rebuilt), Some((&"a", 16)));
    // A different decode with the same pixels cannot
    // prove it once the held bytes are gone, and
    // misses rather than sampling on trust.
    let same = Texels::lazy_with_id(52, || vec![7; 16]);
    assert_eq!(cache.lookup(key(1), &same), None);
    cache.note_miss(key(1), &same);
    assert_eq!(cache.miss_reasons().content_changed, 1);
}

#[test]
fn lookup_hits_by_decode_identity() {
    let mut cache = TextureCache::new(1024);
    let decode = Texels::ready(vec![7; 16]);
    assert!(
        cache
            .insert(key(1), 16, Some(decode.clone()), 16, "a")
            .is_empty()
    );
    // The same decode hits by identity; a different
    // decode with changed pixels still misses, and one
    // with the same pixels hits by content.
    assert_eq!(cache.lookup(key(1), &decode), Some((&"a", 16)));
    let changed = Texels::ready(vec![8; 16]);
    assert_eq!(cache.lookup(key(1), &changed), None);
    let same = Texels::ready(vec![7; 16]);
    assert_eq!(cache.lookup(key(1), &same), Some((&"a", 16)));
    // A rebuilt decode carrying the builder identity hits
    // the retained entry without a byte compare, and an
    // older same-key entry never shadows it.
    let first = Texels::lazy_with_id(41, || vec![9; 16]);
    let rebuilt = Texels::lazy_with_id(41, || vec![9; 16]);
    assert!(
        cache
            .insert(key(2), 16, Some(Texels::ready(vec![7; 16])), 16, "old")
            .is_empty()
    );
    assert!(cache.insert(key(2), 16, Some(first), 16, "new").is_empty());
    assert_eq!(cache.lookup(key(2), &rebuilt), Some((&"new", 16)));
}

#[test]
fn identity_hit_never_forces_the_lazy_decode() {
    let mut cache = TextureCache::new(1024);
    let first = Texels::lazy_with_id(77, || vec![9; 16]);
    assert!(cache.insert(key(1), 16, Some(first), 16, "a").is_empty());
    // The rebuilt decode panics if read: an identity
    // hit must answer from the identity alone and
    // leave it unresident.
    let rebuilt = Texels::lazy_with_id(77, || panic!("identity hit forced a decode"));
    assert_eq!(cache.lookup(key(1), &rebuilt), Some((&"a", 16)));
    assert!(!rebuilt.resident());
    // A different identity still reads for the byte
    // compare, and changed bytes miss.
    let changed = Texels::lazy_with_id(78, || vec![8; 16]);
    assert_eq!(cache.lookup(key(1), &changed), None);
    assert!(changed.resident());
}

#[test]
fn eviction_is_least_recently_used_under_the_cap() {
    // Each entry counts its 16 uploaded bytes; the cap
    // holds two. A new chain first, so the entries the
    // earlier chain inserted are candidates again.
    let mut cache = TextureCache::new(32);
    let one = Texels::lazy_with_id(1, || vec![1; 16]);
    let two = Texels::lazy_with_id(2, || vec![2; 16]);
    let three = Texels::lazy_with_id(3, || vec![3; 16]);
    assert!(
        cache
            .insert(key(1), 16, Some(one.clone()), 16, 1)
            .is_empty()
    );
    assert!(
        cache
            .insert(key(2), 16, Some(two.clone()), 16, 2)
            .is_empty()
    );
    cache.begin_chain();
    // Touching the first makes the second the eviction.
    assert_eq!(cache.lookup(key(1), &one), Some((&1, 16)));
    assert_eq!(
        cache.insert(key(3), 16, Some(three.clone()), 16, 3),
        vec![2]
    );
    assert_eq!(cache.evictions(), 1, "the cap eviction is counted");
    assert_eq!(cache.bytes(), 32, "held bytes sit at the cap");
    assert_eq!(cache.lookup(key(2), &two), None);
    // The miss names its reason: this decode was
    // evicted, not new.
    cache.note_miss(key(2), &two);
    assert_eq!(cache.miss_reasons().evicted, 1);
    assert_eq!(cache.lookup(key(1), &one), Some((&1, 16)));
    assert_eq!(cache.lookup(key(3), &three), Some((&3, 16)));
}

#[test]
fn a_cyclic_working_set_past_the_cap_stops_re_missing() {
    // The phone pattern in miniature: a chain cycles
    // four 16-byte textures through a 48-byte cap.
    // Plain LRU evicts the chain's earliest entries at
    // insert time and every later chain re-misses and
    // re-uploads the overflow whole, forever. Protecting
    // the current chain bounds the misses to the first
    // cycle; the set then sits above the cap, bounded
    // by one chain, until a chain passes it by.
    let mut cache = TextureCache::new(48);
    let sources: Vec<Texels> = (1..=4u64)
        .map(|id| Texels::lazy_with_id(id, move || vec![id as u8; 16]))
        .collect();
    let mut misses = 0;
    for _ in 0..5 {
        cache.begin_chain();
        let mut planned_misses = Vec::new();
        for (at, source) in sources.iter().enumerate() {
            if cache.lookup(key(at as u64 + 1), source).is_none() {
                misses += 1;
                planned_misses.push(at);
            }
        }
        // Uploads retain at the chain's finish, after
        // every lookup, as in a run.
        for at in planned_misses {
            cache.insert(
                key(at as u64 + 1),
                16,
                Some(sources[at].clone()),
                16,
                at as u64 + 1,
            );
        }
    }
    assert_eq!(misses, 4, "only the first cycle misses");
    assert_eq!(cache.evictions(), 0);
    assert_eq!(cache.bytes(), 64, "one chain's set above the cap");
    // A chain that touches none of it and inserts a
    // new set sheds the old one back under the cap.
    cache.begin_chain();
    for id in 5..=7u64 {
        let source = Texels::lazy_with_id(id, move || vec![id as u8; 16]);
        cache.insert(key(id), 16, Some(source), 16, id);
    }
    assert!(cache.bytes() <= 48, "held {} past the cap", cache.bytes());
    assert!(cache.evictions() >= 4);
}

#[test]
fn a_cyclic_set_past_the_ceiling_is_bounded_by_it() {
    // Six 16-byte textures cycle through a 48-byte
    // cap: the set is 96 bytes, past the 72-byte
    // ceiling, so protecting the current chain whole
    // would retain all of it however often it cycles.
    // Past the ceiling the chain's own least recently
    // used entries evict, retained bytes stay at or
    // under the ceiling every cycle, and the overflow
    // re-misses - the price of the bound, paid in
    // uploads instead of unified memory. The four-
    // texture set in the test above sits within the
    // ceiling and is retained whole.
    let mut cache = TextureCache::new(48);
    let sources: Vec<Texels> = (1..=6u64)
        .map(|id| Texels::lazy_with_id(id, move || vec![id as u8; 16]))
        .collect();
    let mut misses = 0;
    for _ in 0..3 {
        cache.begin_chain();
        let mut planned_misses = Vec::new();
        for (at, source) in sources.iter().enumerate() {
            if cache.lookup(key(at as u64 + 1), source).is_none() {
                misses += 1;
                planned_misses.push(at);
            }
        }
        for at in planned_misses {
            cache.insert(
                key(at as u64 + 1),
                16,
                Some(sources[at].clone()),
                16,
                at as u64 + 1,
            );
            assert!(
                cache.bytes() <= 72,
                "retained {} past the ceiling",
                cache.bytes()
            );
        }
    }
    // The first cycle misses all six; each later
    // cycle re-misses only the two the ceiling shed.
    assert_eq!(misses, 10);
    assert!(cache.evictions() > 0, "the ceiling evicted");
    assert_eq!(cache.bytes(), 64);
}

#[test]
fn an_identity_less_source_is_pinned_and_a_missing_one_refused() {
    let mut cache = TextureCache::new(1024);
    // No decode identity: the entry pins the bytes,
    // so dropping every other handle still leaves a
    // content hit instead of a retained image nothing
    // can ever prove.
    assert!(
        cache
            .insert(key(1), 16, Some(Texels::ready(vec![7; 16])), 16, "a")
            .is_empty()
    );
    assert_eq!(
        cache.lookup(key(1), &Texels::ready(vec![7; 16])),
        Some((&"a", 16))
    );
    assert_eq!(cache.lookup(key(1), &Texels::ready(vec![8; 16])), None);
    // No source at all: returned unretained, charging
    // neither the cap nor a promotion.
    assert_eq!(cache.insert(key(2), 16, None, 16, "b"), vec!["b"]);
    assert_eq!(cache.bytes(), 16);
    assert_eq!(cache.promotions(), 1);
}

#[test]
fn an_eviction_charges_once_however_often_it_repeats() {
    // The same decode evicted twice before either
    // miss is charged: each eviction charges once,
    // and a third miss is new again, not a third
    // charge against two evictions.
    let mut cache = TextureCache::new(32);
    let source = |id: u64| Texels::lazy_with_id(id, move || vec![id as u8; 16]);
    cache.insert(key(1), 16, Some(source(1)), 16, 1);
    cache.insert(key(2), 16, Some(source(2)), 16, 2);
    cache.begin_chain();
    cache.insert(key(3), 16, Some(source(3)), 16, 3);
    // Key 1 evicted once. Reinsert it uncharged, then
    // cycle the others out until it evicts again.
    cache.begin_chain();
    cache.insert(key(1), 16, Some(source(1)), 16, 1);
    cache.begin_chain();
    cache.insert(key(4), 16, Some(source(4)), 16, 4);
    cache.begin_chain();
    cache.insert(key(5), 16, Some(source(5)), 16, 5);
    assert_eq!(cache.lookup(key(1), &source(1)), None);
    cache.note_miss(key(1), &source(1));
    cache.note_miss(key(1), &source(1));
    cache.note_miss(key(1), &source(1));
    let reasons = cache.miss_reasons();
    assert_eq!(reasons.evicted, 2, "one charge per eviction");
    assert_eq!(reasons.never_seen, 1);
}

#[test]
fn the_evicted_ring_forgets_past_its_bound() {
    // More evictions than the ring holds: the oldest
    // is forgotten and its miss reads as new, the
    // newest still charges as evicted, and charging
    // it does not resurrect the forgotten one when
    // the ring drops further entries.
    let mut cache = TextureCache::new(16);
    let total = EVICTED_RING_CAP as u64 + 2;
    for id in 1..=total {
        cache.begin_chain();
        let source = Texels::lazy_with_id(id, move || vec![id as u8; 16]);
        cache.insert(key(id), 16, Some(source), 16, id);
    }
    let forgotten = Texels::lazy_with_id(1, || vec![1; 16]);
    cache.note_miss(key(1), &forgotten);
    assert_eq!(cache.miss_reasons().never_seen, 1);
    assert_eq!(cache.miss_reasons().evicted, 0);
    let newest = total - 1;
    let source = Texels::lazy_with_id(newest, move || vec![newest as u8; 16]);
    cache.note_miss(key(newest), &source);
    assert_eq!(cache.miss_reasons().evicted, 1);
    cache.note_miss(key(newest), &source);
    assert_eq!(cache.miss_reasons().evicted, 1, "charged once");
}

#[test]
fn miss_reasons_split_new_changed_and_rekeyed() {
    let mut cache = TextureCache::new(1024);
    let held = Texels::lazy_with_id(61, || vec![7; 16]);
    assert!(cache.insert(key(1), 16, Some(held), 16, "a").is_empty());
    // Changed contents under a held key.
    cache.note_miss(key(1), &Texels::lazy_with_id(62, || vec![8; 16]));
    // The same identity under another shape.
    let mut other = key(1);
    other.levels = 3;
    cache.note_miss(other, &Texels::lazy_with_id(63, || vec![7; 16]));
    // Nothing like it held or evicted.
    cache.note_miss(key(9), &Texels::lazy_with_id(64, || vec![7; 16]));
    let reasons = cache.miss_reasons();
    assert_eq!(reasons.content_changed, 1);
    assert_eq!(reasons.key_changed, 1);
    assert_eq!(reasons.never_seen, 1);
    assert_eq!(reasons.evicted, 0);
}

#[test]
fn same_key_contents_survive_removal_of_the_earliest() {
    let mut cache = TextureCache::new(1024);
    let held: Vec<Texels> = [1u8, 9, 2, 3]
        .iter()
        .map(|&byte| Texels::ready(vec![byte; 16]))
        .collect();
    assert!(
        cache
            .insert(key(1), 16, Some(held[0].clone()), 16, "a")
            .is_empty()
    );
    assert!(
        cache
            .insert(key(2), 16, Some(held[1].clone()), 16, "x")
            .is_empty()
    );
    assert!(
        cache
            .insert(key(1), 16, Some(held[2].clone()), 16, "b")
            .is_empty()
    );
    assert!(
        cache
            .insert(key(1), 16, Some(held[3].clone()), 16, "c")
            .is_empty()
    );
    // Replacing the earliest same-key content removes
    // index 0; the later contents must stay reachable.
    assert_eq!(
        cache.insert(key(1), 16, Some(held[0].clone()), 16, "a2"),
        vec!["a"]
    );
    assert_eq!(cache.lookup(key(1), &held[2]), Some((&"b", 16)));
    assert_eq!(cache.lookup(key(1), &held[3]), Some((&"c", 16)));
    assert_eq!(cache.lookup(key(2), &held[1]), Some((&"x", 16)));
}

#[test]
fn oversized_and_replaced_entries_come_back() {
    let mut cache = TextureCache::new(64);
    // Too large for the cap alone: returned unretained.
    assert_eq!(
        cache.insert(key(1), 16, Some(Texels::ready(vec![1; 16])), 100, 1),
        vec![1]
    );
    assert_eq!(cache.lookup(key(1), &Texels::ready(vec![1; 16])), None);
    // Reinserting the same key and bytes replaces the
    // old payload instead of doubling the accounting.
    let two = Texels::ready(vec![2; 16]);
    assert!(
        cache
            .insert(key(2), 16, Some(two.clone()), 16, 2)
            .is_empty()
    );
    assert_eq!(cache.insert(key(2), 16, Some(two.clone()), 16, 3), vec![2]);
    assert_eq!(cache.lookup(key(2), &two), Some((&3, 16)));
    assert_eq!(cache.drain(), vec![3]);
    assert_eq!(cache.lookup(key(2), &Texels::ready(vec![2; 16])), None);
}

#[test]
fn pricing_counts_the_gpu_image_not_the_source_again() {
    // A mip chain uploads 32 bytes from a 24-byte
    // level 0. Three such images are 96 GPU bytes and
    // fit a 96-byte cap whole; charging the source
    // beside the chain prices each at 56 and evicts
    // the working set it was asked to retain.
    let mut cache = TextureCache::new(96);
    for identity in 1..=3u64 {
        let source = Texels::ready(vec![identity as u8; 24]);
        assert!(
            cache
                .insert(key(identity), 24, Some(source), 32, identity)
                .is_empty(),
            "entry {identity} evicted under a cap its GPU bytes fit"
        );
    }
    assert_eq!(cache.bytes(), 96);
    assert_eq!(cache.evictions(), 0);
}
#[test]
fn a_decode_evicted_under_another_key_reads_as_rekeyed_not_new() {
    // The same decode retained under one key, evicted, then
    // asked for under another (a sampler or upload-spelling
    // change re-keyed it): the miss is a re-keying of known
    // contents, not a never-seen texture. Reading it as new
    // hides key instability behind genuine streaming.
    let mut cache = TextureCache::new(32);
    let one = Texels::lazy_with_id(1, || vec![1; 16]);
    let two = Texels::lazy_with_id(2, || vec![2; 16]);
    let three = Texels::lazy_with_id(3, || vec![3; 16]);
    cache.insert(key(1), 16, Some(one.clone()), 16, 1);
    cache.insert(key(2), 16, Some(two), 16, 2);
    cache.begin_chain();
    cache.insert(key(3), 16, Some(three), 16, 3);
    assert_eq!(cache.evictions(), 1);
    let mut rekeyed = key(1);
    rekeyed.levels = 3;
    cache.note_miss(rekeyed, &one);
    let reasons = cache.miss_reasons();
    assert_eq!(reasons.key_changed, 1);
    assert_eq!(reasons.never_seen, 0);
    assert_eq!(reasons.evicted, 0);
}
