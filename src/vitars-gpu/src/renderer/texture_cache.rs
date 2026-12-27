//! Retained texture cache bookkeeping, written from zero for
//! the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! A cached texture is reused only when identity is proven,
//! not assumed: the descriptor that names the texture and the
//! hash of the guest bytes it was uploaded from must both
//! match what the draw asks for. A failed proof is an upload,
//! never a guess, and the miss is charged to a named reason so
//! the frame log can say why the cache did not answer.
//!
//! This file owns that bookkeeping with no Vulkan handles: the
//! uploaded images and sampled views join it when recording
//! lands, keyed by the identities issued here. What it decides
//! today:
//!
//! - identity proof. The key is the descriptor (guest address,
//!   extent, dimensions, format, mip count); the proof is the
//!   content hash recorded at upload. Same descriptor with
//!   different bytes is a content mismatch and re-uploads;
//!   same bytes under another descriptor is another texture;
//! - retention under a byte cap, priced on the uploaded image
//!   alone. Past the cap, least recently used textures retire,
//!   sparing the current chain's set, which the caller names.
//!   The ceiling is half again the cap: the chain's own
//!   textures may carry retention past the cap to the ceiling
//!   before anything they name is even considered, and past
//!   the ceiling the excess is counted, not forced;
//! - ageing by frame, as with surfaces: untouched past the
//!   time-to-live retires at the sweep, chain-named textures
//!   stand;
//! - miss accounting. Every lookup answers hit or a named miss
//!   reason, and a texture evicted recently charges its next
//!   miss to eviction exactly once, through a bounded ring of
//!   evicted keys, so thrash is a number instead of a feeling.
//!
//! Graveyard rule, as with surfaces: retired identities are
//! for the owner's graveyard, destroyed only after the fence
//! of the frame that last sampled them.

use std::collections::BTreeMap;

/// Default retained byte cap, priced on uploaded images. A
/// starting value for phone measurement to move.
pub const DEFAULT_CAP_BYTES: u64 = 96 * 1024 * 1024;

/// Default frames a texture may stand untouched before the
/// sweep retires it.
pub const DEFAULT_TTL_FRAMES: u64 = 240;

/// Evicted keys remembered for miss charging. Bounded, so the
/// ring itself never becomes retention.
pub const EVICTED_RING: usize = 64;

/// The descriptor that names one guest texture. Every field is
/// part of the identity: the same bytes at another format or
/// mip count are another texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TextureKey {
    pub addr: u32,
    pub bytes: u64,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub mip_count: u32,
}

impl TextureKey {
    /// Whether this descriptor can name a texture at all.
    pub fn names_texture(self) -> bool {
        self.addr != 0 && self.bytes != 0 && self.width != 0 && self.height != 0
    }
}

/// Identity of one retained texture, issued in record order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TextureId(u64);

impl TextureId {
    pub fn sequence(self) -> u64 {
        self.0
    }
}

/// One retained texture as the cache knows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureRecord {
    pub key: TextureKey,
    /// Hash of the guest bytes this texture was uploaded from:
    /// the identity proof a later hit must match.
    pub content_hash: u64,
    /// Uploaded image bytes, what the cap prices.
    pub image_bytes: u64,
    pub recorded_seq: u64,
    pub last_used_frame: u64,
}

/// Why a lookup did not answer from the cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissReason {
    /// Nothing stands under this descriptor and nothing was
    /// recently evicted under it: a first upload.
    Absent,
    /// The descriptor stands, the guest bytes changed: the
    /// texture re-uploads under the same descriptor.
    ContentMismatch,
    /// This descriptor was evicted recently and the miss is
    /// charged to that eviction, once.
    Evicted,
    /// The descriptor names no texture (null address, empty
    /// extent or dimension).
    InvalidDescriptor,
}

/// One lookup answer: proved hit, or miss with its reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    Hit(TextureId),
    Miss(MissReason),
}

/// What recording one texture retired to hold the cap, in
/// retirement order, for the owner's graveyard.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Retired {
    pub ids: Vec<TextureId>,
    pub bytes: u64,
}

/// Retained guest textures: records by descriptor, the
/// evicted ring, and the counters a frame log reads.
#[derive(Debug)]
pub struct TextureCache {
    by_key: BTreeMap<TextureKey, TextureId>,
    records: BTreeMap<TextureId, TextureRecord>,
    evicted: Vec<TextureKey>,
    cap_bytes: u64,
    ttl_frames: u64,
    retained_bytes: u64,
    next_seq: u64,
    hits: u64,
    misses: [u64; 4],
    retired_for_cap: u64,
    retired_for_age: u64,
    ceiling_exceeded: u64,
}

impl TextureCache {
    pub fn new(cap_bytes: u64, ttl_frames: u64) -> Self {
        Self {
            by_key: BTreeMap::new(),
            records: BTreeMap::new(),
            evicted: Vec::new(),
            cap_bytes,
            ttl_frames,
            retained_bytes: 0,
            next_seq: 0,
            hits: 0,
            misses: [0; 4],
            retired_for_cap: 0,
            retired_for_age: 0,
            ceiling_exceeded: 0,
        }
    }

    /// The hard ceiling: half again the cap. Chain-named
    /// textures may carry retention to here; past it the
    /// excess is counted.
    pub fn ceiling_bytes(&self) -> u64 {
        self.cap_bytes + self.cap_bytes / 2
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn retained_bytes(&self) -> u64 {
        self.retained_bytes
    }

    pub fn record(&self, id: TextureId) -> Option<&TextureRecord> {
        self.records.get(&id)
    }

    fn charge_miss(&mut self, reason: MissReason) -> Lookup {
        let slot = match reason {
            MissReason::Absent => 0,
            MissReason::ContentMismatch => 1,
            MissReason::Evicted => 2,
            MissReason::InvalidDescriptor => 3,
        };
        self.misses[slot] += 1;
        Lookup::Miss(reason)
    }

    /// Look one texture up by descriptor and content proof. A
    /// hit touches the texture at `frame`. A miss names its
    /// reason and is charged once; an evicted descriptor
    /// charges eviction on its first miss after eviction and
    /// absence after that.
    pub fn lookup(&mut self, key: TextureKey, content_hash: u64, frame: u64) -> Lookup {
        if !key.names_texture() {
            return self.charge_miss(MissReason::InvalidDescriptor);
        }
        match self.by_key.get(&key).copied() {
            Some(id) => {
                let record = self.records.get_mut(&id).expect("indexed record");
                if record.content_hash != content_hash {
                    return self.charge_miss(MissReason::ContentMismatch);
                }
                record.last_used_frame = frame;
                self.hits += 1;
                Lookup::Hit(id)
            }
            None => {
                if let Some(position) = self.evicted.iter().position(|evicted| *evicted == key) {
                    self.evicted.remove(position);
                    self.charge_miss(MissReason::Evicted)
                } else {
                    self.charge_miss(MissReason::Absent)
                }
            }
        }
    }

    /// Record one uploaded texture. Recording under a
    /// descriptor that already stands replaces it: the old
    /// identity retires to the graveyard set returned here,
    /// because changed bytes under one descriptor are a new
    /// upload of the same named texture. Past the cap, least
    /// recently used textures outside `chain` retire; the one
    /// just recorded never retires under its own recording.
    pub fn record_texture(
        &mut self,
        key: TextureKey,
        content_hash: u64,
        image_bytes: u64,
        frame: u64,
        chain: &[TextureId],
    ) -> Option<(TextureId, Retired)> {
        if !key.names_texture() {
            return None;
        }
        let mut retired = Retired::default();
        if let Some(old) = self.by_key.remove(&key) {
            let one = self.retire_id(old, false);
            retired.bytes += one.bytes;
            retired.ids.extend(one.ids);
        }
        let id = TextureId(self.next_seq);
        self.next_seq += 1;
        self.by_key.insert(key, id);
        self.records.insert(
            id,
            TextureRecord {
                key,
                content_hash,
                image_bytes,
                recorded_seq: id.0,
                last_used_frame: frame,
            },
        );
        self.retained_bytes = self.retained_bytes.saturating_add(image_bytes);
        let capped = self.enforce_cap(id, chain);
        retired.bytes += capped.bytes;
        retired.ids.extend(capped.ids);
        Some((id, retired))
    }

    /// Retire one texture by identity. `remember` charges its
    /// next miss to eviction; replacement does not, because
    /// the descriptor stands again at once.
    fn retire_id(&mut self, id: TextureId, remember: bool) -> Retired {
        let mut retired = Retired::default();
        if let Some(record) = self.records.remove(&id) {
            self.by_key.remove(&record.key);
            self.retained_bytes = self.retained_bytes.saturating_sub(record.image_bytes);
            retired.bytes = record.image_bytes;
            retired.ids.push(id);
            if remember {
                if self.evicted.len() >= EVICTED_RING {
                    self.evicted.remove(0);
                }
                self.evicted.push(record.key);
            }
        }
        retired
    }

    /// Hold the cap by retiring least recently used textures
    /// outside the current chain. Chain textures may carry
    /// retention past the cap to the ceiling; past the ceiling
    /// with nothing retireable standing, the excess is
    /// counted, not forced.
    fn enforce_cap(&mut self, keep: TextureId, chain: &[TextureId]) -> Retired {
        let mut retired = Retired::default();
        while self.retained_bytes > self.cap_bytes {
            let victim = self
                .records
                .iter()
                .filter(|(id, _)| **id != keep && !chain.contains(id))
                .min_by_key(|(_, record)| (record.last_used_frame, record.recorded_seq))
                .map(|(id, _)| *id);
            let Some(victim) = victim else {
                if self.retained_bytes > self.ceiling_bytes() {
                    self.ceiling_exceeded += 1;
                }
                break;
            };
            let one = self.retire_id(victim, true);
            retired.bytes += one.bytes;
            retired.ids.extend(one.ids);
            self.retired_for_cap += 1;
        }
        retired
    }

    /// Age sweep at `frame`: textures outside the current
    /// chain untouched for more than the time-to-live retire,
    /// oldest use first.
    pub fn sweep(&mut self, frame: u64, chain: &[TextureId]) -> Retired {
        let mut doomed: Vec<(u64, TextureId)> = self
            .records
            .iter()
            .filter(|(id, record)| {
                !chain.contains(id)
                    && frame.saturating_sub(record.last_used_frame) > self.ttl_frames
            })
            .map(|(id, record)| (record.last_used_frame, *id))
            .collect();
        doomed.sort();
        let mut retired = Retired::default();
        for (_, id) in doomed {
            let one = self.retire_id(id, true);
            retired.bytes += one.bytes;
            retired.ids.extend(one.ids);
            self.retired_for_age += 1;
        }
        retired
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self, reason: MissReason) -> u64 {
        let slot = match reason {
            MissReason::Absent => 0,
            MissReason::ContentMismatch => 1,
            MissReason::Evicted => 2,
            MissReason::InvalidDescriptor => 3,
        };
        self.misses[slot]
    }

    pub fn retired_for_cap(&self) -> u64 {
        self.retired_for_cap
    }

    pub fn retired_for_age(&self) -> u64 {
        self.retired_for_age
    }

    pub fn ceiling_exceeded(&self) -> u64 {
        self.ceiling_exceeded
    }
}

impl Default for TextureCache {
    fn default() -> Self {
        Self::new(DEFAULT_CAP_BYTES, DEFAULT_TTL_FRAMES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(addr: u32) -> TextureKey {
        TextureKey {
            addr,
            bytes: 0x1_0000,
            width: 256,
            height: 256,
            format: 12,
            mip_count: 1,
        }
    }

    #[test]
    fn identity_is_proven_by_descriptor_and_content() {
        let mut cache = TextureCache::new(1 << 20, 1000);
        assert_eq!(
            cache.lookup(key(0x1000), 42, 1),
            Lookup::Miss(MissReason::Absent)
        );
        let (id, _) = cache
            .record_texture(key(0x1000), 42, 4096, 1, &[])
            .expect("record");
        assert_eq!(cache.lookup(key(0x1000), 42, 2), Lookup::Hit(id));
        // Same descriptor, changed bytes: re-upload, by name.
        assert_eq!(
            cache.lookup(key(0x1000), 43, 3),
            Lookup::Miss(MissReason::ContentMismatch)
        );
        // Same bytes, another descriptor field: another texture.
        let mut other_format = key(0x1000);
        other_format.format = 13;
        assert_eq!(
            cache.lookup(other_format, 42, 3),
            Lookup::Miss(MissReason::Absent)
        );
        let mut other_mips = key(0x1000);
        other_mips.mip_count = 4;
        assert_eq!(
            cache.lookup(other_mips, 42, 3),
            Lookup::Miss(MissReason::Absent)
        );
        // A descriptor naming no texture refuses by name.
        assert_eq!(
            cache.lookup(key(0), 42, 3),
            Lookup::Miss(MissReason::InvalidDescriptor)
        );
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.misses(MissReason::Absent), 3);
        assert_eq!(cache.misses(MissReason::ContentMismatch), 1);
        assert_eq!(cache.misses(MissReason::InvalidDescriptor), 1);
    }

    #[test]
    fn recording_under_a_standing_descriptor_replaces_it() {
        let mut cache = TextureCache::new(1 << 20, 1000);
        let (old, _) = cache
            .record_texture(key(0x1000), 42, 4096, 1, &[])
            .expect("first upload");
        let (new, retired) = cache
            .record_texture(key(0x1000), 43, 4096, 2, &[])
            .expect("re-upload");
        assert_eq!(retired.ids, vec![old], "old identity to the graveyard");
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.retained_bytes(), 4096);
        assert_eq!(cache.lookup(key(0x1000), 43, 3), Lookup::Hit(new));
        assert_eq!(
            cache.lookup(key(0x1000), 42, 3),
            Lookup::Miss(MissReason::ContentMismatch)
        );
    }

    #[test]
    fn the_cap_retires_lru_outside_the_chain_and_charges_eviction_once() {
        let mut cache = TextureCache::new(10_000, 1000);
        let (a, _) = cache
            .record_texture(key(0x1000), 1, 4000, 1, &[])
            .expect("a");
        let (b, _) = cache
            .record_texture(key(0x2000), 2, 4000, 2, &[])
            .expect("b");
        assert_eq!(cache.lookup(key(0x1000), 1, 5), Lookup::Hit(a));
        // c passes the cap; b is least recently used.
        let (_c, retired) = cache
            .record_texture(key(0x3000), 3, 4000, 6, &[])
            .expect("c");
        assert_eq!(retired.ids, vec![b]);
        assert_eq!(cache.retained_bytes(), 8000);
        // The evicted descriptor charges eviction once, then
        // absence: thrash is counted, not double-charged.
        assert_eq!(
            cache.lookup(key(0x2000), 2, 7),
            Lookup::Miss(MissReason::Evicted)
        );
        assert_eq!(
            cache.lookup(key(0x2000), 2, 8),
            Lookup::Miss(MissReason::Absent)
        );
        assert_eq!(cache.misses(MissReason::Evicted), 1);
    }

    #[test]
    fn chain_textures_carry_retention_to_the_ceiling() {
        let mut cache = TextureCache::new(10_000, 1000);
        assert_eq!(cache.ceiling_bytes(), 15_000);
        let (a, _) = cache
            .record_texture(key(0x1000), 1, 6000, 1, &[])
            .expect("a");
        let (b, _) = cache
            .record_texture(key(0x2000), 2, 6000, 2, &[a])
            .expect("b");
        // Past the cap, a is chain-named and stands: retention
        // 12,000 is under the ceiling, nothing counted.
        assert_eq!(cache.retained_bytes(), 12_000);
        assert_eq!(cache.ceiling_exceeded(), 0);
        assert!(cache.record(a).is_some());
        // Past the ceiling with the whole set chain-named, the
        // excess is counted, not forced.
        let (_c, retired) = cache
            .record_texture(key(0x3000), 3, 6000, 3, &[a, b])
            .expect("c");
        assert!(retired.ids.is_empty());
        assert_eq!(cache.retained_bytes(), 18_000);
        assert_eq!(cache.ceiling_exceeded(), 1);
    }

    #[test]
    fn the_sweep_retires_untouched_textures_outside_the_chain() {
        let mut cache = TextureCache::new(1 << 20, 10);
        let (old, _) = cache
            .record_texture(key(0x1000), 1, 100, 1, &[])
            .expect("old");
        let (chained, _) = cache
            .record_texture(key(0x2000), 2, 100, 1, &[])
            .expect("chained");
        let (fresh, _) = cache
            .record_texture(key(0x3000), 3, 100, 1, &[])
            .expect("fresh");
        assert_eq!(cache.lookup(key(0x3000), 3, 15), Lookup::Hit(fresh));
        let retired = cache.sweep(16, &[chained]);
        assert_eq!(retired.ids, vec![old]);
        assert_eq!(cache.retired_for_age(), 1);
        assert!(cache.record(chained).is_some(), "chain texture stands");
        assert!(cache.record(fresh).is_some());
        // Exactly at the horizon nothing retires.
        assert!(cache.sweep(25, &[chained]).ids.is_empty());
    }

    #[test]
    fn the_evicted_ring_is_bounded() {
        let mut cache = TextureCache::new(100, 1000);
        // Each recording past the cap evicts the previous one.
        for i in 0..(EVICTED_RING as u32 + 10) {
            cache
                .record_texture(key(0x1000 + i * 0x1000), 1, 100, i as u64, &[])
                .expect("record");
        }
        // The earliest evictions fell out of the ring and
        // charge absence; a recent one still charges eviction.
        assert_eq!(
            cache.lookup(key(0x1000), 1, 1000),
            Lookup::Miss(MissReason::Absent)
        );
        let recent = 0x1000 + (EVICTED_RING as u32 + 8) * 0x1000;
        assert_eq!(
            cache.lookup(key(recent), 1, 1000),
            Lookup::Miss(MissReason::Evicted)
        );
    }

    /// Speed shape, run explicitly. Synthetic: 512 retained
    /// textures, the probe naming one, against a flat walk of
    /// the same descriptors. It prices the lookup shape on
    /// this host only, not the old renderer, Mali or phone
    /// frame times.
    #[test]
    #[ignore = "bench: run with --ignored"]
    fn bench_lookup_against_flat_walk_synthetic() {
        let mut cache = TextureCache::new(1 << 30, u64::MAX);
        let mut flat: Vec<(TextureKey, u64)> = Vec::new();
        for i in 0..512u32 {
            let k = key(0x1000_0000 + i * 0x2_0000);
            cache
                .record_texture(k, i as u64, 0x1_0000, 1, &[])
                .expect("record");
            flat.push((k, i as u64));
        }
        let probe = key(0x1000_0000 + 400 * 0x2_0000);
        let rounds = 20_000;

        let start = std::time::Instant::now();
        let mut walk_hits = 0usize;
        for _ in 0..rounds {
            if flat.iter().any(|(k, hash)| *k == probe && *hash == 400) {
                walk_hits += 1;
            }
        }
        let walk = start.elapsed();

        let start = std::time::Instant::now();
        let mut hits = 0usize;
        for frame in 0..rounds {
            if matches!(cache.lookup(probe, 400, frame), Lookup::Hit(_)) {
                hits += 1;
            }
        }
        eprintln!(
            "texture lookup x{rounds} (synthetic): flat walk {walk:?}, cache {:?}",
            start.elapsed()
        );
        assert_eq!(hits, walk_hits);
    }
}
