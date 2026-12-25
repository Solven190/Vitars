//! Retained depth-stencil surfaces: their identity and intent,
//! the store a scene loads from and leaves behind, writeback
//! planning, sampling shape and the pooled depth images.

use super::*;

/// One retained depth-stencil surface's identity: guest depth
/// address, raster extent, the Vulkan depth format it was
/// stored in and its sample count. A load at another extent,
/// format or count is another surface, not a reinterpretation
/// of this one: per-sample depth has no exact spelling at a
/// different count.
pub(super) type DepthKey = (u32, u32, u32, i32, u32);

#[cfg(test)]
pub(super) fn depth_key(addr: u32, width: u32, height: u32, format: vk::Format) -> DepthKey {
    depth_key_samples(addr, width, height, format, 1)
}

pub(super) fn depth_key_samples(
    addr: u32,
    width: u32,
    height: u32,
    format: vk::Format,
    samples: u32,
) -> DepthKey {
    (addr, width, height, format.as_raw(), samples)
}

/// Estimated retained size of one depth-stencil surface, at the
/// widest format this renderer chooses: the cap accounting only,
/// never a guest layout claim.
pub(super) fn depth_bytes(width: u32, height: u32, samples: u32) -> usize {
    (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(samples.max(1) as usize)
        .saturating_mul(8)
}

/// Retained depth-stencil cap, as for colour: a display-sized
/// surface is about 4 MiB at the estimate above, so this holds a
/// deferred frame's hand-offs without growing without bound.
pub(super) const DEPTH_RETAINED_CAP: usize = 64 << 20;

/// What one scene asks of depth retention: the surface a
/// FORCE_LOAD scene starts from, and the surface a FORCE_STORE
/// scene leaves behind. This mirrors the wgpu chain's hand-off
/// exactly, gates included: a scene with no draws produces no
/// pass there, so neither bit acts, while a scene whose draws
/// all skip still begins and ends its pass and loads and stores
/// as named; both bits are no-ops when the scene names no depth
/// surface (`depth_addr` zero, whatever a split load address
/// says), the load reads the split load surface when one is
/// named and the scene's own otherwise, and the store always
/// names the scene's own. A load with nothing retained under
/// its key starts cleared, as there; nothing is read from or
/// written to guest memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DepthIntent {
    pub(super) load: Option<DepthKey>,
    pub(super) store: Option<DepthKey>,
}

pub(super) fn depth_intent(
    scene: &RenderScene,
    width: u32,
    height: u32,
    format: vk::Format,
    samples: u32,
    zls_on: bool,
) -> DepthIntent {
    if !zls_on || scene.depth_addr == 0 || scene.draws.is_empty() {
        return DepthIntent {
            load: None,
            store: None,
        };
    }
    let load = (scene.zls_control & 0x2 != 0).then(|| {
        let from = if scene.depth_load_addr != 0 {
            scene.depth_load_addr
        } else {
            scene.depth_addr
        };
        depth_key_samples(from, width, height, format, samples)
    });
    let store =
        (scene.zls_control & 0x4 != 0)
            .then(|| depth_key_samples(scene.depth_addr, width, height, format, samples));
    DepthIntent { load, store }
}

/// Depth-stencil surfaces kept as GPU images, keyed by
/// [`DepthKey`]: the wgpu chain's saved depth, held here as
/// images in transfer-source layout, ready for a load copy.
/// Generic over the payload so the bookkeeping - staging,
/// commit, cap, age, invalidation - is testable without a
/// device; the renderer instantiates it with `DepthImage` and
/// destroys through the callback every removal goes through.
///
/// Three stores serve one chain: staged stores land in a
/// pending store a later load pass in the same chain already
/// reads, and only a chain that drew whole commits them here;
/// a surface a later pass samples but the guest never stored
/// lands in a sampled store that lives for the chain alone,
/// so sampling it never makes it loadable across frames. A
/// refused chain discards both and invalidates the named
/// surfaces, because the software chain drew that frame instead.
/// Bounded like the colour store: past the cap the store clears
/// wholesale at commit, never under a live chain, and untouched
/// surfaces age out on the same horizon.
pub(super) struct DepthStore<T> {
    pub(super) entries: HashMap<DepthKey, DepthEntry<T>>,
    pub(super) bytes: usize,
    pub(super) frame: u64,
    /// Staging order, so a commit drains in pass order: cap
    /// eviction and cross-surface invalidation then replay the
    /// chain's writes in the order the guest made them.
    pub(super) next_seq: u64,
}

pub(super) struct DepthEntry<T> {
    pub(super) payload: T,
    /// The separate stencil plane's guest address, 0 when the
    /// surface has none: invalidation and stencil sampling name
    /// the surface by it, the key names only the depth plane.
    pub(super) stencil_addr: u32,
    pub(super) bytes: usize,
    pub(super) touched: u64,
    pub(super) seq: u64,
}

/// A retained surface's guest byte extent, for overlap: the depth
/// plane at four bytes a texel. Invalidation alone prices a
/// surface this way - the key spells no guest format or stride
/// to price exact, and over-wide there only retires a retained
/// surface early, never refuses or binds stale bytes. A claim
/// judgement prices [`depth_plane_ranges_or_sample`] instead.
pub(super) fn depth_guest_bytes(key: DepthKey) -> u64 {
    (key.1 as u64)
        .saturating_mul(key.2 as u64)
        .saturating_mul(u64::from(key.4.max(1)))
        .saturating_mul(4)
}

/// A retained surface's stencil plane extent: one byte a texel.
pub(super) fn stencil_guest_bytes(key: DepthKey) -> u64 {
    (key.1 as u64)
        .saturating_mul(key.2 as u64)
        .saturating_mul(u64::from(key.4.max(1)))
}

/// Whether either plane of the surface `key` and `stencil_addr`
/// name overlaps a guest range.
pub(super) fn surface_overlaps(key: DepthKey, stencil_addr: u32, addr: u32, range: u64) -> bool {
    ranges_overlap(addr, range, key.0, depth_guest_bytes(key))
        || ranges_overlap(addr, range, stencil_addr, stencil_guest_bytes(key))
}

impl<T> DepthStore<T> {
    pub(super) fn new() -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            frame: 0,
            next_seq: 0,
        }
    }

    /// A new frame chain: age the store and drop surfaces
    /// nothing has touched past the reclaim horizon.
    pub(super) fn begin_frame(&mut self, destroy: &mut dyn FnMut(T)) {
        self.frame += 1;
        let frame = self.frame;
        let expired: Vec<DepthKey> = self
            .entries
            .iter()
            .filter(|(_, entry)| frame - entry.touched > RETAINED_TTL_FRAMES)
            .map(|(key, _)| *key)
            .collect();
        for key in expired {
            if let Some(entry) = self.entries.remove(&key) {
                self.bytes -= entry.bytes;
                destroy(entry.payload);
            }
        }
    }

    pub(super) fn peek(&self, key: &DepthKey) -> Option<&T> {
        self.entries.get(key).map(|entry| &entry.payload)
    }

    /// Mark a surface used this frame, so a hand-off a title
    /// makes every frame never ages out under it.
    pub(super) fn touch(&mut self, key: &DepthKey) {
        if let Some(entry) = self.entries.get_mut(key) {
            entry.touched = self.frame;
        }
    }

    /// Remove one surface whole, for an in-place load whose
    /// pass stores it back under the same key at finish.
    pub(super) fn take(&mut self, key: &DepthKey) -> Option<T> {
        self.entries.remove(key).map(|entry| {
            self.bytes -= entry.bytes;
            entry.payload
        })
    }

    /// Stage a store inside a chain: replace the same surface
    /// and invalidate overlapping ones, but enforce no cap - a
    /// later pass in the chain may still load what was staged,
    /// and the cap is a commit-time bound.
    pub(super) fn stage(
        &mut self,
        key: DepthKey,
        stencil_addr: u32,
        payload: T,
        bytes: usize,
        destroy: &mut dyn FnMut(T),
    ) {
        self.invalidate_overlapping(key, stencil_addr, destroy);
        if let Some(old) = self.entries.remove(&key) {
            self.bytes -= old.bytes;
            destroy(old.payload);
        }
        self.bytes += bytes;
        let seq = self.next_seq;
        self.next_seq += 1;
        self.entries.insert(
            key,
            DepthEntry {
                payload,
                stencil_addr,
                bytes,
                touched: self.frame,
                seq,
            },
        );
    }

    /// Commit one staged surface: as `stage`, plus the cap. A
    /// surface larger than the whole cap is not kept, and still
    /// invalidates what it overwrote; past the cap the store
    /// clears wholesale rather than evicting under a live chain.
    pub(super) fn record(
        &mut self,
        key: DepthKey,
        stencil_addr: u32,
        payload: T,
        bytes: usize,
        destroy: &mut dyn FnMut(T),
    ) {
        self.invalidate_overlapping(key, stencil_addr, destroy);
        if bytes > DEPTH_RETAINED_CAP {
            if let Some(old) = self.entries.remove(&key) {
                self.bytes -= old.bytes;
                destroy(old.payload);
            }
            destroy(payload);
            return;
        }
        let replaced = self.entries.get(&key).map_or(0, |entry| entry.bytes);
        if self.bytes - replaced + bytes > DEPTH_RETAINED_CAP {
            self.discard(destroy);
        } else if let Some(old) = self.entries.remove(&key) {
            self.bytes -= old.bytes;
            destroy(old.payload);
        }
        self.bytes += bytes;
        let seq = self.next_seq;
        self.next_seq += 1;
        self.entries.insert(
            key,
            DepthEntry {
                payload,
                stencil_addr,
                bytes,
                touched: self.frame,
                seq,
            },
        );
    }

    /// Drop every surface overlapping a guest range: a refused
    /// frame's named colour and depth surfaces were written by
    /// another writer.
    pub(super) fn invalidate_range(&mut self, addr: u32, range: u64, destroy: &mut dyn FnMut(T)) {
        self.invalidate_range_except(addr, range, None, destroy);
    }

    /// As `invalidate_range`, sparing one key: the surface the
    /// same pass just staged, whose store is the later write
    /// when a pass's colour and depth surfaces overlap.
    pub(super) fn invalidate_range_except(
        &mut self,
        addr: u32,
        range: u64,
        except: Option<DepthKey>,
        destroy: &mut dyn FnMut(T),
    ) {
        let dropped: Vec<DepthKey> = self
            .entries
            .iter()
            .filter(|(key, entry)| {
                Some(**key) != except && surface_overlaps(**key, entry.stencil_addr, addr, range)
            })
            .map(|(key, _)| *key)
            .collect();
        for key in dropped {
            if let Some(entry) = self.entries.remove(&key) {
                self.bytes -= entry.bytes;
                destroy(entry.payload);
            }
        }
    }

    /// Drop the surfaces a new store at `key` overwrites: any
    /// other retained surface whose guest range it overlaps is
    /// no longer what that address holds.
    pub(super) fn invalidate_overlapping(
        &mut self,
        key: DepthKey,
        stencil_addr: u32,
        destroy: &mut dyn FnMut(T),
    ) {
        let dropped: Vec<DepthKey> = self
            .entries
            .iter()
            .filter(|(other, entry)| {
                **other != key
                    && (surface_overlaps(
                        **other,
                        entry.stencil_addr,
                        key.0,
                        depth_guest_bytes(key),
                    ) || surface_overlaps(
                        **other,
                        entry.stencil_addr,
                        stencil_addr,
                        stencil_guest_bytes(key),
                    ))
            })
            .map(|(other, _)| *other)
            .collect();
        for other in dropped {
            if let Some(entry) = self.entries.remove(&other) {
                self.bytes -= entry.bytes;
                destroy(entry.payload);
            }
        }
    }

    /// Empty the store, destroying every payload: a discarded
    /// pending store, or the wholesale clear past the cap.
    pub(super) fn discard(&mut self, destroy: &mut dyn FnMut(T)) {
        self.bytes = 0;
        for (_, entry) in self.entries.drain() {
            destroy(entry.payload);
        }
    }

    /// Take every staged surface out for commit in staging
    /// order, so the commit replays the chain's stores in pass
    /// order rather than hash order.
    pub(super) fn drain(&mut self) -> Vec<(DepthKey, DepthEntry<T>)> {
        self.bytes = 0;
        let mut staged: Vec<(DepthKey, DepthEntry<T>)> = self.entries.drain().collect();
        staged.sort_by_key(|(_, entry)| entry.seq);
        staged
    }
}

/// The surface a FORCE_LOAD starts from: a store staged
/// earlier in the chain is the newest at its key, and the
/// committed store answers otherwise.
pub(super) fn depth_load<'a, T>(
    pending: &'a DepthStore<T>,
    committed: &'a DepthStore<T>,
    key: &DepthKey,
) -> Option<&'a T> {
    pending.peek(key).or_else(|| committed.peek(key))
}

/// Stage one pass's depth store, retiring every older surface
/// its guest range overwrites. Overlapping pending surfaces go
/// with the stage itself; overlapping committed surfaces go
/// now too, except the same key, which the staged store
/// shadows until commit replaces it - leaving any other
/// committed surface would let a later load in the chain fall
/// back to a shadow the store already overwrote. Retained
/// colour overlapping the depth surface is likewise no longer
/// what that memory holds. A chain that later refuses
/// invalidates its named depth surface whole, so retiring
/// these at stage time loses nothing a refusal would keep.
pub(super) fn stage_depth<T>(
    pending: &mut DepthStore<T>,
    committed: &mut DepthStore<T>,
    sampled: &mut DepthStore<T>,
    retained: &mut RetainedTargets,
    key: DepthKey,
    stencil_addr: u32,
    payload: T,
    bytes: usize,
    destroy: &mut dyn FnMut(T),
    destroy_colour: &mut dyn FnMut(ColourImage),
) {
    pending.stage(key, stencil_addr, payload, bytes, destroy);
    committed.invalidate_overlapping(key, stencil_addr, destroy);
    // The stored surface is the newest at its planes: an older
    // surface kept only for a sample there no longer answers.
    sampled.invalidate_range(key.0, depth_guest_bytes(key), destroy);
    sampled.invalidate_range(stencil_addr, stencil_guest_bytes(key), destroy);
    retained.invalidate_range(key.0, depth_guest_bytes(key), destroy_colour);
    retained.invalidate_range(stencil_addr, stencil_guest_bytes(key), destroy_colour);
}

/// Retire the surfaces a drawn colour target overwrites:
/// pending depth stores from earlier passes, committed depth
/// and retained colour alike, so a later load or sample starts
/// cleared rather than resurrecting what the colour pass
/// replaced - a single scene's colour is not recorded, so
/// without this its target's older retained image would stand
/// stale behind it. The same pass's own staged depth store is
/// spared: within one pass the depth store is the later
/// write, matching the commit order that records colour
/// before committing depth. A chain that later refuses
/// invalidates its named colour target whole, so retiring
/// these at draw time loses nothing either; a chain that drew
/// records the new image at commit.
pub(super) fn colour_written<T>(
    pending: &mut DepthStore<T>,
    committed: &mut DepthStore<T>,
    sampled: &mut DepthStore<T>,
    retained: &mut RetainedTargets,
    addr: u32,
    range: u64,
    keep_pending: Option<DepthKey>,
    keep_sampled: Option<DepthKey>,
    destroy: &mut dyn FnMut(T),
    destroy_colour: &mut dyn FnMut(ColourImage),
) {
    pending.invalidate_range_except(addr, range, keep_pending, destroy);
    committed.invalidate_range(addr, range, destroy);
    sampled.invalidate_range_except(addr, range, keep_sampled, destroy);
    retained.invalidate_range(addr, range, destroy_colour);
}

/// Record one drawn pass's colour at chain commit, retiring
/// committed depth its target overwrites. Pending depth is
/// untouched: a store staged after this colour pass is the
/// later write and commits behind the record, retiring the
/// colour in turn; a store staged before it was already
/// retired when the colour pass drew.
pub(super) fn record_colour<T>(
    retained: &mut RetainedTargets,
    committed: &mut DepthStore<T>,
    key: RetainedKey,
    gpu: Option<ColourImage>,
    cpu: Option<Arc<[u8]>>,
    bytes: usize,
    destroy: &mut dyn FnMut(T),
    destroy_colour: &mut dyn FnMut(ColourImage),
) {
    retained.record(key, gpu, cpu, bytes, destroy_colour);
    committed.invalidate_range(key.0, surface_bytes(key.3, key.1, key.2, key.4), destroy);
}

/// Commit a drawn chain's staged depth stores in pass order,
/// retiring retained colour each depth surface overwrites -
/// including colour recorded at this same commit from a pass
/// the store followed. A store too large for the cap still
/// wrote its guest surface, so its colour goes whether or not
/// the depth itself is kept.
pub(super) fn commit_depth<T>(
    pending: &mut DepthStore<T>,
    committed: &mut DepthStore<T>,
    retained: &mut RetainedTargets,
    keep_colour_addr: Option<u32>,
    destroy: &mut dyn FnMut(T),
    destroy_colour: &mut dyn FnMut(ColourImage),
) {
    for (key, entry) in pending.drain() {
        retained.invalidate_range_except_addr(
            key.0,
            depth_guest_bytes(key),
            keep_colour_addr,
            destroy_colour,
        );
        retained.invalidate_range_except_addr(
            entry.stencil_addr,
            stencil_guest_bytes(key),
            keep_colour_addr,
            destroy_colour,
        );
        committed.record(key, entry.stencil_addr, entry.payload, entry.bytes, destroy);
    }
}

/// The guest range a scene's depth store writes, when it
/// stores at all: the same gates `depth_intent` spells, at the
/// colour target's extent, which is the depth attachment's.
pub(super) fn depth_store_range(scene: &RenderScene, zls_on: bool) -> Option<(u32, u64)> {
    if !zls_on || scene.depth_addr == 0 || scene.draws.is_empty() || scene.zls_control & 0x4 == 0 {
        return None;
    }
    let (extent, samples) = match scene.target.as_ref() {
        Some(target) => ((target.width, target.height), scene_samples(target)),
        None => (depth_only_extent(scene)?, 1),
    };
    Some((
        scene.depth_addr,
        (extent.0 as u64)
            .saturating_mul(extent.1 as u64)
            .saturating_mul(u64::from(samples))
            .saturating_mul(4),
    ))
}

/// One scene's depth writeback, planned whole: the guest
/// planes it names and the stride their rows land at.
/// `width`/`height` are the stored extent the planes hold:
/// the sample grid where the pass rasterised at the
/// guest's multisample count, the raster extent at one
/// sample. `samples` is that raster count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DepthWritebackPlan {
    pub(super) depth_addr: u32,
    pub(super) stencil_addr: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) stride_samples: u32,
    pub(super) samples: u32,
    pub(super) write_depth: bool,
    pub(super) write_stencil: bool,
    /// The guest depth sample form, by `zlsControl` format.
    pub(super) guest_format: u32,
}

/// Whether a scene's stored depth-stencil is read back for
/// guest memory, and in what plane form. Every published
/// format qualifies in its own sample form - `DF32`/`DF32M`
/// f32 depth, `S8` stencil alone, the `_S8` pair beside a
/// separate stencil plane, packed `S8D24`, `D16` - and only
/// linear, at a stride covering the pass,
/// within the caller's texel cap: a full-size surface is
/// consumed on the GPU and reading it back every frame would
/// stall for bytes no CPU reader walks, exactly the colour
/// writeback's rule. The `zlsControl` fields are the ones
/// `sceGxmDepthStencilSurfaceInit` packs: format at
/// `0x07EEE000`, type at `0x00011000` (0 is linear), stride
/// in samples at bits 10:3 as `stride / 32 - 1`. A
/// depth-only pass plans at its depth extent, one
/// sample: the Android head plans the same surface from
/// the captured extent, so the harvest pairs.
pub(super) fn depth_writeback_plan(
    scene: &RenderScene,
    zls_on: bool,
    cap_texels: u32,
) -> Option<DepthWritebackPlan> {
    depth_writeback_plan_mode(
        scene,
        zls_on,
        cap_texels,
        vitars_platform::knobs::msaa_mode(),
    )
}

/// As [`depth_writeback_plan`], at a named anti-aliasing
/// mode: the guest planes hold the guest count's sample
/// grid whatever the colour surface stores, so only a
/// pass rasterised at that count spells them exact. A
/// forced count of its own has no exact spelling at the
/// guest grid and the writeback is held back by name; one
/// sample (the setting off, a raw64 surface) keeps the
/// raster-extent writeback those paths already land.
pub(super) fn depth_writeback_plan_mode(
    scene: &RenderScene,
    zls_on: bool,
    cap_texels: u32,
    mode: vitars_platform::knobs::MsaaMode,
) -> Option<DepthWritebackPlan> {
    if cap_texels == 0 || depth_store_range(scene, zls_on).is_none() {
        return None;
    }
    // A depth-only pass names its extent through the
    // depth surface alone and rasterises at one sample:
    // the capture carries no count for it.
    let (extent, guest_samples, samples) = match scene.target.as_ref() {
        Some(target) => {
            let guest_samples = match target.multisample {
                0 => 1,
                1 => 2,
                2 => 4,
                _ => return None,
            };
            let samples = if vitars_platform::gpu::raw64_color_format(target.format) {
                1
            } else {
                target_sample_count(target.multisample, target.msaa_downscale, mode)
                    .unwrap_or(1)
            };
            ((target.width, target.height), guest_samples, samples)
        }
        None => (depth_only_extent(scene)?, 1, 1),
    };
    if samples > 1 && samples != guest_samples {
        note_once(format!(
            "depth writeback held back at {:#x}: rasterised at {samples} samples \
             where the guest planes hold the {guest_samples}-sample grid",
            scene.depth_addr
        ));
        return None;
    }
    let (scale_x, scale_y) = sample_scale_for_count(samples);
    let (width, height) = (
        extent.0.saturating_mul(scale_x),
        extent.1.saturating_mul(scale_y),
    );
    if width == 0
        || height == 0
        || (width as u64).saturating_mul(height as u64) > cap_texels as u64
        || scene.zls_control & 0x0001_1000 != 0
    {
        return None;
    }
    let stride_samples = (((scene.zls_control >> 3) & 0xff) + 1) * 32;
    if stride_samples < width {
        return None;
    }
    let guest_format = scene.zls_control & 0x07EE_E000;
    let (write_depth, write_stencil) = match guest_format {
        // DF32, DF32M, D16: depth alone.
        0x0004_4000 | 0x000C_C000 | 0x0244_4000 => (true, false),
        // DF32_S8, DF32M_S8: depth beside a stencil plane.
        0x0006_6000 | 0x000E_E000 => (true, scene.stencil_addr != 0),
        // S8D24: stencil packed over depth in one word.
        0x0126_6000 => (true, true),
        // S8: stencil alone, in its own plane.
        0x0002_2000 if scene.stencil_addr != 0 => (false, true),
        _ => return None,
    };
    Some(DepthWritebackPlan {
        depth_addr: scene.depth_addr,
        stencil_addr: scene.stencil_addr,
        width,
        height,
        stride_samples,
        samples,
        write_depth,
        write_stencil,
        guest_format,
    })
}

/// The guest ranges one scene's depth planes occupy,
/// depth plane then stencil plane, each at its own stride
/// and sample width: a strided row lands far past the
/// tight extent, and an unknown format is taken at the
/// widest sample so an overlap is never missed. A packed
/// surface holds no separate stencil plane; a
/// stencil-only surface no depth plane; a D16 plane two
/// bytes a sample, ending where the next surface begins
/// rather than claiming it at four. The planes occupy
/// their ranges whether or not the pass stores them: a
/// retained surface a later pass samples is the same
/// guest allocation. `None` where no extent states the
/// plane's size.
pub(super) fn depth_plane_ranges(scene: &RenderScene) -> Option<[(u32, u64); 2]> {
    // A depth-only plane lands at its depth extent, one
    // sample, as it rasterised.
    let (extent, samples) = match scene.target.as_ref() {
        Some(target) => ((target.width, target.height), scene_samples(target)),
        None => (depth_only_extent(scene)?, 1),
    };
    // Rows land at the stored height: a multisampled
    // plane's rows are sample rows. A stride spelling
    // under the stored width never shrinks the range
    // below the tight extent the plane holds.
    let (scale_x, scale_y) = sample_scale_for_count(samples);
    let stride =
        ((((scene.zls_control >> 3) & 0xff) + 1) * 32).max(extent.0.saturating_mul(scale_x));
    let rows = |sample: u64| {
        (stride as u64)
            .saturating_mul(sample)
            .saturating_mul(u64::from(extent.1) * u64::from(scale_y))
    };
    let (depth_sample, stencil) = match scene.zls_control & 0x07EE_E000 {
        0x0002_2000 => (0, true),
        0x0126_6000 => (4, false),
        0x0244_4000 => (2, false),
        0x0004_4000 | 0x000C_C000 => (4, false),
        _ => (4, true),
    };
    Some([
        (scene.depth_addr, rows(depth_sample)),
        (
            if stencil { scene.stencil_addr } else { 0 },
            if stencil { rows(1) } else { 0 },
        ),
    ])
}

/// [`depth_plane_ranges`] for a claim judgement, where
/// an extentless plane claims one widest sample at each
/// address it names, as it did at the default extent:
/// every refusal pricing a plane spells it this way, so
/// no site prices four bytes a texel plus a stencil
/// texel the format never wrote.
pub(super) fn depth_plane_ranges_or_sample(scene: &RenderScene) -> [(u32, u64); 2] {
    depth_plane_ranges(scene).unwrap_or([(scene.depth_addr, 4), (scene.stencil_addr, 1)])
}

/// The injectable plane writer one scene spells, where
/// its guest form is known exactly: a published format,
/// one sample (a multisampled plane's guest grid is the
/// sample rows, whose aspect copy is a separate path
/// the mixed reconstruction does not take), a stated
/// extent, and the stencil plane named where the format
/// writes one separately. The type field spells
/// `LINEAR` (0), whose tight rows inject whole, or
/// `TILED` (0x11000), whose origin segment alone
/// injects - the measured writer is tiled, its first
/// four guest bytes the descriptor's last texel, and
/// the layout past the first tile row is not
/// established in this tree (see [`PlaneLayout`]). An
/// unknown format, a type value neither of those, or a
/// multisampled plane returns `None`: its bytes have
/// no established guest form here and a descriptor
/// crossing it refuses as it always has. Whole-plane
/// consumers keep their own linear rule: the depth
/// writeback and the stencil mirror still refuse a
/// tiled plane whole, and an exact plane sample reads
/// the retained image by address and extent, where
/// the guest layout never enters.
pub(super) fn plane_writer(scene: &RenderScene) -> Option<PlaneWriter> {
    let layout = match scene.zls_control & 0x0001_1000 {
        0 => PlaneLayout::Linear,
        0x0001_1000 => PlaneLayout::Tiled,
        _ => return None,
    };
    if scene.depth_addr == 0 {
        return None;
    }
    let guest_format = scene.zls_control & 0x07EE_E000;
    match guest_format {
        // DF32, DF32M, D16, packed S8D24: no separate
        // stencil plane to name.
        0x0004_4000 | 0x000C_C000 | 0x0244_4000 | 0x0126_6000 => {}
        // DF32_S8, DF32M_S8, S8: the stencil plane is
        // named or its bytes are nowhere to inject from.
        0x0006_6000 | 0x000E_E000 | 0x0002_2000 if scene.stencil_addr != 0 => {}
        _ => return None,
    }
    let (width, height, samples) = match scene.target.as_ref() {
        Some(target) => (target.width, target.height, scene_samples(target)),
        None => {
            let (width, height) = depth_only_extent(scene)?;
            (width, height, 1)
        }
    };
    if width == 0 || height == 0 || samples != 1 {
        return None;
    }
    Some(PlaneWriter {
        depth_addr: scene.depth_addr,
        stencil_addr: scene.stencil_addr,
        width,
        height,
        stride_samples: ((((scene.zls_control >> 3) & 0xff) + 1) * 32).max(width),
        guest_format,
        layout,
    })
}

/// The guest ranges one scene's depth store writes: its
/// planes' ranges, where it stores at all.
pub(super) fn depth_store_ranges(scene: &RenderScene, zls_on: bool) -> Option<[(u32, u64); 2]> {
    depth_store_range(scene, zls_on)?;
    depth_plane_ranges(scene)
}

/// Whether a later pass writes over either plane of a planned
/// depth writeback - colour or a depth store, either plane
/// against either - so the store is no longer the surface's
/// final contents and its bytes must not be written back over
/// the later write.
pub(super) fn depth_writeback_superseded(
    later_scenes: &[RenderScene],
    zls_on: bool,
    plan: &DepthWritebackPlan,
) -> bool {
    let depth_sample = if plan.guest_format == 0x0244_4000 { 2 } else { 4 };
    let planes = [
        (
            if plan.write_depth { plan.depth_addr } else { 0 },
            (plan.stride_samples as u64)
                .saturating_mul(depth_sample)
                .saturating_mul(plan.height as u64),
        ),
        (
            if plan.write_stencil && plan.guest_format != 0x0126_6000 {
                plan.stencil_addr
            } else {
                0
            },
            (plan.stride_samples as u64).saturating_mul(plan.height as u64),
        ),
    ];
    later_scenes.iter().any(|later| {
        let colour = later.target.as_ref().is_some_and(|target| {
            !later.draws.is_empty()
                && planes.iter().any(|&(addr, range)| {
                    ranges_overlap(
                        target.data_addr,
                        target_bytes(target),
                        addr,
                        range,
                    )
                })
        });
        let depth = depth_store_ranges(later, zls_on).is_some_and(|ranges| {
            ranges.iter().any(|&(addr, range)| {
                planes
                    .iter()
                    .any(|&(plane, span)| ranges_overlap(addr, range, plane, span))
            })
        });
        colour || depth
    })
}

/// The guest depth plane from the aspect copies: tight rows
/// in the surface's sample form. A float aspect copies its
/// texels whole for the f32 forms; the unorm aspects widen
/// to window depth first, then the guest form quantises it -
/// packed over the stencil byte for `S8D24`, to a u16 for
/// `D16`. `None` when a copy is not whole for its format, so
/// a short readback writes nothing.
pub(super) fn encode_guest_depth(
    guest_format: u32,
    format: vk::Format,
    copied_depth: &[u8],
    copied_stencil: &[u8],
    texels: usize,
) -> Option<Vec<u8>> {
    // Window depth per texel, from whichever aspect copy the
    // device format produced.
    let mut window = Vec::with_capacity(texels);
    match format {
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D32_SFLOAT => {
            if copied_depth.len() != texels.checked_mul(4)? {
                return None;
            }
            for word in copied_depth.chunks_exact(4) {
                window.push(f32::from_le_bytes(word.try_into().ok()?));
            }
        }
        vk::Format::D24_UNORM_S8_UINT => {
            if copied_depth.len() != texels.checked_mul(4)? {
                return None;
            }
            for word in copied_depth.chunks_exact(4) {
                let depth = u32::from_le_bytes(word.try_into().ok()?) & 0x00ff_ffff;
                window.push(depth as f32 / 16_777_215.0);
            }
        }
        vk::Format::D16_UNORM => {
            if copied_depth.len() != texels.checked_mul(2)? {
                return None;
            }
            for word in copied_depth.chunks_exact(2) {
                let depth = u16::from_le_bytes(word.try_into().ok()?);
                window.push(depth as f32 / 65_535.0);
            }
        }
        _ => return None,
    }
    let mut out = Vec::new();
    match guest_format {
        // DF32/DF32M and their _S8 pair: f32 window depth. A
        // stored depth is never negative, so the DF32M mask
        // bit in the sign position reads clear, as the sample
        // conversion already spells it.
        0x0004_4000 | 0x000C_C000 | 0x0006_6000 | 0x000E_E000 => {
            out.reserve(texels.checked_mul(4)?);
            for depth in window {
                out.extend_from_slice(&depth.to_le_bytes());
            }
        }
        // S8D24: the stencil byte over a 24-bit depth.
        0x0126_6000 => {
            if copied_stencil.len() != texels {
                return None;
            }
            out.reserve(texels.checked_mul(4)?);
            for (depth, stencil) in window.iter().zip(copied_stencil) {
                let depth24 = (depth.clamp(0.0, 1.0) * 16_777_215.0).round() as u32;
                out.extend_from_slice(&(((*stencil as u32) << 24) | depth24).to_le_bytes());
            }
        }
        // D16: a 16-bit integer depth.
        0x0244_4000 => {
            out.reserve(texels.checked_mul(2)?);
            for depth in window {
                let depth16 = (depth.clamp(0.0, 1.0) * 65_535.0).round() as u16;
                out.extend_from_slice(&depth16.to_le_bytes());
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Bytes one depth-aspect copy texel occupies in a buffer.
pub(super) fn depth_copy_texel_bytes(format: vk::Format) -> Option<u64> {
    match format {
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT => {
            Some(4)
        }
        vk::Format::D16_UNORM => Some(2),
        _ => None,
    }
}

/// Mark the chain targets a depth store overwrites as no
/// longer live colour: a later pass composing onto or sampling
/// one must not load the image the depth write replaced. The
/// readbacks themselves stay in the chain outcome - they are
/// what those passes drew - only their standing as the
/// surface's current image ends.
pub(super) fn mark_superseded(
    ranges: &[(u32, u64)],
    live: &mut [bool],
    addr: u32,
    range: u64,
    keep: Option<usize>,
) {
    for (index, ((target_addr, target_range), live)) in
        ranges.iter().zip(live.iter_mut()).enumerate()
    {
        // The final composite keeps standing over its own
        // depth store: the store aliases the picture the
        // chain presents, and retiring it leaves the frame
        // with no final image at all - black where the
        // composite drew. An earlier surface a store
        // overwrites still ends, as guest bytes say.
        if Some(index) != keep && ranges_overlap(addr, range, *target_addr, *target_range) {
            *live = false;
        }
    }
}

/// Mark what one scene's depth store supersedes, at the
/// ranges its guest format actually writes: a depth-only
/// format writes no stencil plane however its stencil
/// address aliases a colour surface, a stencil-only
/// format no depth plane, and each plane lands at its
/// own stride. Pricing both planes tight and always
/// retired colour surfaces no store ever touched.
pub(super) fn mark_depth_store_superseded(
    ranges: &[(u32, u64)],
    live: &mut [bool],
    scene: &RenderScene,
    zls_on: bool,
    keep: Option<usize>,
) {
    if let Some(store_ranges) = depth_store_ranges(scene, zls_on) {
        for (addr, range) in store_ranges {
            mark_superseded(ranges, live, addr, range, keep);
        }
    }
}

/// Which plane of a retained depth-stencil surface a texture
/// binding names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum DepthPlane {
    Depth,
    Stencil,
}

/// A guest texture descriptor that names a depth or stencil
/// plane exactly: the base format and swizzle selector the
/// conversion must reproduce. The formats are the ones a depth
/// surface is sampled through, as the CPU decode spells them:
/// `F32`/`F32M` (0x12/0x13, one float lane routed by SWIZZLE1),
/// `X8U24` (0x15, a stencil byte over a 24-bit depth,
/// routed by SWIZZLE2) and `U16` (0x09, a 16-bit unorm lane
/// routed by SWIZZLE1, the D16 surface's own spelling) for
/// the depth plane, and `U8` (0x00, SWIZZLE1) for a separate
/// stencil plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct DepthSampleSpec {
    pub(super) plane: DepthPlane,
    pub(super) base_format: u32,
    pub(super) selector: u32,
}

impl DepthSampleSpec {
    /// Whether the conversion reads the stencil aspect.
    pub(super) fn needs_stencil(self) -> bool {
        self.plane == DepthPlane::Stencil || self.base_format == 0x15
    }

    /// Whether the conversion reads the depth aspect.
    pub(super) fn needs_depth(self) -> bool {
        self.plane == DepthPlane::Depth
    }
}

/// The depth-sample spec a texture descriptor declares, or
/// `None` when it is not the exact shape of a plane sample:
/// one face, one level (a depth surface has no mip chain to
/// read), optionally guest bytes nothing wrote (the witness
/// that the surface lives on the GPU, as for a rendered
/// target), no gamma decode, no compressed or planar payload, and a row
/// pitch at least the tight pitch of the plane it names - a
/// wider pitch is the surface's own stride spelling, whose
/// padding the tight converted image replaces, so the texel
/// grid is still exact. A descriptor that fails any of these
/// is an ordinary texture or a reinterpretation, never a
/// plane sample. The witness is waived only for a sample
/// whose plane an earlier pass in the same chain wrote: the
/// chain proves which surface the address names, whatever an
/// earlier frame or allocation left in guest memory. A sample
/// only a previous frame's retained surface answers still
/// needs it, so a recycled allocation the guest wrote is
/// never claimed for that surface.
pub(super) fn depth_sample_shape(
    texture: &GxmTexture,
    require_unwritten: bool,
) -> Option<DepthSampleSpec> {
    if texture.faces != 1
        || texture.levels > 1
        || (require_unwritten && !texture.guest_bytes_unwritten)
        || texture.gamma
        // F32/F32M descriptors widen to the half seam
        // as ordinary textures; the plane sample is the
        // same descriptor either way.
        || !(texture.texel == TexelSeam::Rgba8
            || (matches!(texture.base_format, 0x12 | 0x13)
                && texture.texel == TexelSeam::Rgba16Float))
        || texture.width == 0
        || texture.height == 0
        || texture.compressed.is_some()
        || texture.raw.is_some()
        || texture.planar_yuv.is_some()
    {
        return None;
    }
    let selector = (texture.swizzle >> 12) & 0x7;
    let (plane, tight_row_bytes) = match texture.base_format {
        0x12 | 0x13 => (DepthPlane::Depth, texture.width.checked_mul(4)?),
        // X8U24 names its two lanes SD or DS; no other selector
        // is established for it.
        0x15 if selector <= 1 => (DepthPlane::Depth, texture.width.checked_mul(4)?),
        0x09 => (DepthPlane::Depth, texture.width.checked_mul(2)?),
        0x00 => (DepthPlane::Stencil, texture.width),
        _ => return None,
    };
    if texture.row_bytes < tight_row_bytes {
        return None;
    }
    Some(DepthSampleSpec {
        plane,
        base_format: texture.base_format,
        selector,
    })
}

/// Which passes a later pass samples the depth or
/// stencil of, by exact descriptor: the writer retains
/// its surface for the chain even when the guest never
/// stores it. One reverse pass collects the later
/// bindings' exact-sample keys; judging every pass
/// against every later draw again was quadratic in the
/// chain's scenes for the same verdict. A later
/// descriptor crossing from an earlier colour surface
/// into this pass's planes retains it the same way: the
/// mixed reconstruction injects its guest bytes where
/// the plane wrote last, and skipping the writer would
/// leave that tail reading the overlay's zero grace.
/// That judgement is deliberately the cheap superset -
/// a known-format plane, a reconstruction-shaped
/// descriptor tight-crossing it and overlapping an
/// earlier colour surface - and substitution decides
/// exactness whole.
pub(super) fn retain_depth_flags(scenes: &[RenderScene]) -> Vec<bool> {
    let mut later: std::collections::HashSet<(u32, u32, u32, DepthPlane)> =
        std::collections::HashSet::new();
    // Later plane addresses at any extent, for a writer
    // whose extent nothing states: a binding naming its
    // plane cannot be proved another surface's, so the
    // skip guard retains it.
    let mut later_planes: std::collections::HashSet<(u32, DepthPlane)> =
        std::collections::HashSet::new();
    // Later descriptors a mixed reconstruction could
    // spell, whole: their tight rows decide the crossing.
    let mut later_mixed: Vec<GxmTexture> = Vec::new();
    let mut flags = vec![false; scenes.len()];
    for (index, scene) in scenes.iter().enumerate().rev() {
        // The extents a later descriptor may name this
        // pass's planes at: the colour target's raster
        // and stored grids, or a depth-only pass's depth
        // extent. No target and no depth extent leaves
        // the extent unstated, judged by address alone.
        let extents: Option<[(u32, u32); 2]> =
            if scene.depth_addr == 0 && scene.stencil_addr == 0 {
                None
            } else {
                match scene.target.as_ref() {
                    Some(target) => {
                        let (scale_x, scale_y) =
                            sample_scale_for_count(scene_samples(target));
                        Some([
                            (target.width, target.height),
                            (
                                target.width.saturating_mul(scale_x),
                                target.height.saturating_mul(scale_y),
                            ),
                        ])
                    }
                    None => scene.depth_extent.map(|extent| [extent, extent]),
                }
            };
        let colour_addr = scene.target.as_ref().map_or(0, |target| target.data_addr);
        let plane = |addr: u32, plane: DepthPlane| {
            addr != 0
                && addr != colour_addr
                && match extents {
                    Some(extents) => extents
                        .iter()
                        .any(|&(width, height)| later.contains(&(addr, width, height, plane))),
                    None => later_planes.contains(&(addr, plane)),
                }
        };
        flags[index] = plane(scene.depth_addr, DepthPlane::Depth)
            || plane(scene.stencil_addr, DepthPlane::Stencil);
        if !flags[index] && let Some(writer) = plane_writer(scene) {
            flags[index] = later_mixed.iter().any(|texture| {
                writer.ranges().iter().any(|&(addr, bytes)| {
                    descriptor_tight_intersects_range(texture, addr, bytes)
                }) && scenes[..index].iter().any(|earlier| {
                    earlier.target.as_ref().is_some_and(|target| {
                        ranges_overlap(
                            texture.data_addr,
                            texture_guest_bytes(texture),
                            target.data_addr,
                            target_bytes(target),
                        )
                    })
                })
            });
        }
        for bound in scene
            .draws
            .iter()
            .filter(|draw| draw_rasterises(scene, draw))
            .filter_map(|draw| draw.gxp.as_ref())
            .flat_map(|gxp| gxp.textures.iter().chain(gxp.vertex_textures.iter()))
        {
            if let Some(spec) = depth_sample_shape(&bound.tex, false) {
                later.insert((
                    bound.tex.data_addr,
                    bound.tex.width,
                    bound.tex.height,
                    spec.plane,
                ));
                later_planes.insert((bound.tex.data_addr, spec.plane));
            }
            if bound.tex.faces == 1
                && bound.tex.compressed.is_none()
                && bound.tex.planar_yuv.is_none()
                && descriptor_bytes(bound.tex.base_format).is_some()
                && !later_mixed.iter().any(|held| {
                    held.data_addr == bound.tex.data_addr
                        && held.width == bound.tex.width
                        && held.height == bound.tex.height
                        && held.row_bytes == bound.tex.row_bytes
                        && held.base_format == bound.tex.base_format
                })
            {
                later_mixed.push(bound.tex.clone());
            }
        }
    }
    flags
}

/// Which store a sampled surface was found in, newest first:
/// a surface retained for sampling this chain, a store staged
/// this chain, then the committed surface an earlier frame
/// stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DepthSampleSource {
    Sampled,
    Pending,
    Committed,
}

/// The retained surface a plane sample names, by plane
/// address and exact extent, in newest-first store order.
pub(super) fn depth_sample_lookup<'a, T>(
    sampled: &'a DepthStore<T>,
    pending: &'a DepthStore<T>,
    committed: &'a DepthStore<T>,
    addr: u32,
    width: u32,
    height: u32,
    plane: DepthPlane,
) -> Option<(DepthSampleSource, DepthKey, &'a T)> {
    let find = |store: &'a DepthStore<T>| {
        store.entries.iter().find_map(|(key, entry)| {
            let plane_addr = match plane {
                DepthPlane::Depth => key.0,
                DepthPlane::Stencil => entry.stencil_addr,
            };
            let (scale_x, scale_y) = sample_scale_for_count(key.4);
            let raster = key.1 == width && key.2 == height;
            let stored = key.1.saturating_mul(scale_x) == width
                && key.2.saturating_mul(scale_y) == height;
            (plane_addr == addr && plane_addr != 0 && (raster || stored))
                .then_some((*key, &entry.payload))
        })
    };
    find(sampled)
        .map(|(key, payload)| (DepthSampleSource::Sampled, key, payload))
        .or_else(|| find(pending).map(|(key, payload)| (DepthSampleSource::Pending, key, payload)))
        .or_else(|| {
            find(committed).map(|(key, payload)| (DepthSampleSource::Committed, key, payload))
        })
}

/// The channel routing a conversion writes, as a WGSL
/// expression over `d` (the depth lane) and `s` (the stencil
/// lane, normalised). The single-lane table is SWIZZLE1 as
/// the CPU decode spells it; X8U24 routes its two lanes SD
/// or DS over a depth quantised to the 24 bits the guest
/// texel holds, and U16 its one lane over the 16 bits.
pub(super) fn depth_convert_routing(spec: DepthSampleSpec) -> String {
    let swizzle1 = |lane: &str| match spec.selector {
        0 => format!("vec4<f32>({lane}, 0.0, 0.0, 1.0)"),
        1 => format!("vec4<f32>({lane}, 0.0, 0.0, 0.0)"),
        2 => format!("vec4<f32>({lane}, 1.0, 1.0, 1.0)"),
        3 => format!("vec4<f32>({lane}, {lane}, {lane}, {lane})"),
        4 => format!("vec4<f32>({lane}, {lane}, {lane}, 0.0)"),
        5 => format!("vec4<f32>({lane}, {lane}, {lane}, 1.0)"),
        6 => format!("vec4<f32>(0.0, 0.0, 0.0, {lane})"),
        _ => format!("vec4<f32>(1.0, 1.0, 1.0, {lane})"),
    };
    match (spec.plane, spec.base_format) {
        (DepthPlane::Stencil, _) => swizzle1("s"),
        // F32M's sign bit is a flag over the magnitude; a stored
        // depth is never negative, so the lane is the value.
        (DepthPlane::Depth, 0x12 | 0x13) => swizzle1("d"),
        (DepthPlane::Depth, 0x09) => swizzle1("d16"),
        (DepthPlane::Depth, _) if spec.selector == 1 => "vec4<f32>(d24, s, 0.0, 1.0)".to_string(),
        (DepthPlane::Depth, _) => "vec4<f32>(s, d24, 0.0, 1.0)".to_string(),
    }
}

/// The conversion shader for one spec: a fullscreen triangle
/// loading each texel of the retained surface's depth and
/// stencil aspects and writing the guest texel the binding
/// declares. The stored depth is already the guest's window
/// depth - the clip fixup writes the viewport mapping, not a
/// range remap - so no re-encoding stands between the
/// attachment and the sample.
pub(super) fn depth_convert_wgsl(spec: DepthSampleSpec, samples: u32, expand: bool) -> String {
    // A multisampled source loads per sample: the stored
    // grid's own sample where the descriptor names it,
    // sample zero at the raster extent otherwise.
    let (scale_x, scale_y) = sample_scale_for_count(samples);
    let mut wgsl = String::new();
    if spec.needs_depth() {
        wgsl.push_str(if samples > 1 {
            "@group(0) @binding(0) var depth_tex: texture_depth_multisampled_2d;
"
        } else {
            "@group(0) @binding(0) var depth_tex: texture_depth_2d;
"
        });
    }
    if spec.needs_stencil() {
        wgsl.push_str(if samples > 1 {
            "@group(0) @binding(1) var stencil_tex: texture_multisampled_2d<u32>;
"
        } else {
            "@group(0) @binding(1) var stencil_tex: texture_2d<u32>;
"
        });
    }
    wgsl.push_str(
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
             let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
             return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
         }
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
",
    );
    if expand && samples > 1 {
        wgsl.push_str(&format!(
            "    let grid = vec2<u32>(pos.xy);
             let at = vec2<i32>(grid / vec2<u32>({scale_x}u, {scale_y}u));
             let sample = (grid.y % {scale_y}u) * {scale_x}u + (grid.x % {scale_x}u);
"
        ));
    } else {
        wgsl.push_str(
            "    let at = vec2<i32>(pos.xy);
             let sample = 0u;
",
        );
    }
    if spec.needs_depth() {
        wgsl.push_str(
            "    let d = textureLoad(depth_tex, at, sample);
",
        );
        if spec.base_format == 0x15 {
            wgsl.push_str(
                "    let d24 = round(clamp(d, 0.0, 1.0) * 16777215.0) / 16777215.0;
",
            );
        }
        if spec.base_format == 0x09 {
            wgsl.push_str(
                "    let d16 = round(clamp(d, 0.0, 1.0) * 65535.0) / 65535.0;
",
            );
        }
    }
    if spec.needs_stencil() {
        wgsl.push_str(
            "    let s = f32(textureLoad(stencil_tex, at, sample).r) / 255.0;
",
        );
    }
    wgsl.push_str(&format!(
        "    return {};
}}
",
        depth_convert_routing(spec)
    ));
    wgsl
}

/// One retained depth-stencil image, its memory and the
/// attachment view of its whole aspect. The image rests in
/// transfer-source layout between uses; a conversion reads
/// one plane through a view made for that scene alone. The
/// shape rides along so a replaced surface returns to the
/// pool a later store of the same shape reuses, as a
/// retained colour image does: creating the image, its
/// memory and its view a store, every frame, was steady
/// driver work no pool served.
pub(super) struct DepthImage {
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) format: vk::Format,
    pub(super) samples: u32,
    /// Created with sampled usage, for a later conversion
    /// to read; a pooled image without it never serves a
    /// store that needs it.
    pub(super) sampleable: bool,
}

impl DepthImage {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device or waited the fence
        // of the last submission naming this image, and it was
        // created on this device.
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Pooled retained depth images kept for reuse by shape,
/// by count and by estimated bytes, as the colour pool
/// bounds its own.
const DEPTH_POOL_CAP: usize = 12;
const DEPTH_POOL_BYTES: u64 = 32 << 20;

/// Return a replaced retained depth image to the pool for
/// a later store of the same shape, or destroy it past
/// the cap. The caller proved nothing submitted still
/// names it.
pub(super) fn recycle_depth(
    pool: &mut Vec<DepthImage>,
    device: &ash::Device,
    image: DepthImage,
) {
    let held: u64 = pool
        .iter()
        .map(|held| depth_bytes(held.width, held.height, held.samples) as u64)
        .sum();
    if pool.len() >= DEPTH_POOL_CAP
        || held + depth_bytes(image.width, image.height, image.samples) as u64
            > DEPTH_POOL_BYTES
    {
        image.destroy(device);
    } else {
        pool.push(image);
    }
}

/// The destroy callback retained depth removals go
/// through, recycling by shape.
pub(super) fn depth_recycler<'a>(
    pool: &'a mut Vec<DepthImage>,
    device: ash::Device,
) -> impl FnMut(DepthImage) + 'a {
    move |image| recycle_depth(pool, &device, image)
}

/// Take a pooled retained depth image of exactly this
/// shape, when one is held. Sampled usage is a superset:
/// an image created with it serves a store that does not
/// need it, never the other way.
pub(super) fn take_pooled_depth(
    pool: &mut Vec<DepthImage>,
    width: u32,
    height: u32,
    format: vk::Format,
    samples: u32,
    sampleable: bool,
) -> Option<DepthImage> {
    let index = pool.iter().position(|held| {
        held.width == width
            && held.height == height
            && held.format == format
            && held.samples == samples
            && (held.sampleable || !sampleable)
    })?;
    Some(pool.swap_remove(index))
}
