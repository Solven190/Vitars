//! Logical surface state at submission, and deferred
//! destruction.
//!
//! A pass's depth store, depth sample retention and overlap
//! retirements used to land in `finish_scene`, after its
//! fence. A later pass planning before that fence therefore
//! missed the depth surface the earlier pass stored, and
//! could name a retained surface the earlier finish was
//! about to retire and destroy, so the chain drained
//! mid-frame to apply the bookkeeping first. The handles
//! are all known at recording, as the retained colour
//! handle already was, so the bookkeeping now lands when
//! the pass is recorded for submission: later planning
//! sees exactly the state a drain would have produced,
//! and queue order plus the recording's barriers order
//! the GPU work itself. Only destruction waits: a retired
//! image an in-flight submission may still name moves to
//! the graveyard and is destroyed or recycled once the
//! chain has drained, never pooled for reuse before then.

use super::*;

/// Pipeline and sampler cache sizes a chain begins by
/// evicting past, and the hard sizes creation refuses
/// past. Eviction destroys objects in-flight submissions
/// name, so it runs only where no chain is in flight; a
/// chain crossing the soft size grows the cache until
/// the next chain begins instead of draining for the
/// cap. The hard sizes bound that growth: a single chain
/// creating thousands of new pipelines or samplers
/// refuses by name, as a full cache always could.
///
/// Each cache evicts only its own coldest entries, down
/// to three quarters of its cap. The wholesale clear
/// this replaces destroyed both caches when either
/// filled: a title whose sampler spellings crossed 256
/// while 96 pipelines stood held recreated every
/// pipeline - shader translation included - on every
/// chain, which was the whole record cost.
pub(super) const PIPELINE_CACHE_CAP: usize = 512;
pub(super) const SAMPLER_CACHE_CAP: usize = 256;
pub(super) const PIPELINE_CACHE_HARD_CAP: usize = 4096;
pub(super) const SAMPLER_CACHE_HARD_CAP: usize = 2048;

/// How many of a cache's coldest entries a chain begin
/// evicts: none under the soft cap, else down to three
/// quarters of it, so eviction amortises instead of
/// firing every chain at the boundary.
pub(super) fn eviction_count(len: usize, cap: usize) -> usize {
    if len >= cap {
        len - (cap - cap / 4)
    } else {
        0
    }
}

/// Images retired while submissions naming them may still
/// be in flight: overlapped retained colour and depth, and
/// texture-cache evictions. Lookup state drops them at
/// once; the handles wait here for the drain that proves
/// nothing submitted names them.
#[derive(Default)]
pub(super) struct Graveyard {
    pub(super) depth: Vec<DepthImage>,
    pub(super) colour: Vec<ColourImage>,
    pub(super) textures: Vec<CachedTextureImage>,
}

impl Graveyard {
    /// Destroy every held image, recycling colour and
    /// depth by shape for a later pass. The caller drained
    /// the chain or waited the scene's fence, so nothing
    /// submitted can still name a held image, and a
    /// recycled image is only reused after that proof.
    pub(super) fn flush(
        &mut self,
        device: &ash::Device,
        colour_pool: &mut Vec<ColourImage>,
        depth_pool: &mut Vec<DepthImage>,
    ) {
        for image in self.depth.drain(..) {
            recycle_depth(depth_pool, device, image);
        }
        for image in self.textures.drain(..) {
            image.destroy(device);
        }
        for image in self.colour.drain(..) {
            recycle_colour(colour_pool, device, image);
        }
    }

    /// Destroy every held image without recycling: the
    /// renderer's drop, after its idle.
    pub(super) fn destroy_all(&mut self, device: &ash::Device) {
        for image in self.depth.drain(..) {
            image.destroy(device);
        }
        for image in self.textures.drain(..) {
            image.destroy(device);
        }
        for image in self.colour.drain(..) {
            image.destroy(device);
        }
    }
}

/// Run a drain attempt over `flights`; on error drop every
/// flight still held before returning it. Dropping a flight
/// idles the device through its `SceneResources` where a
/// submission may still run, so the caller's error path -
/// recycling live colour, invalidating the chain, flushing
/// the graveyard, destroying pending depth - only ever runs
/// after that idle, never under an in-flight submission
/// naming the images it destroys. A flush or fence error
/// therefore cannot leave flights alive behind it.
pub(super) fn idle_flights_on_error<T, E>(
    flights: &mut Vec<T>,
    attempt: impl FnOnce(&mut Vec<T>) -> Result<(), E>,
) -> Result<(), E> {
    match attempt(flights) {
        Ok(()) => Ok(()),
        Err(error) => {
            flights.clear();
            Err(error)
        }
    }
}

/// What one recorded pass registers in the surface stores
/// before the next pass plans: its depth store or sampled
/// retention with the image it rendered into, the surface
/// it loaded, and the colour range it wrote.
pub(super) struct PassRegistration<T> {
    pub(super) depth_store: Option<DepthKey>,
    pub(super) depth_sample_store: Option<DepthKey>,
    /// The image the store or sampled retention stages:
    /// the staged image the pass rendered into, or the
    /// loaded surface it adopted in place.
    pub(super) depth_payload: Option<T>,
    pub(super) stencil_addr: u32,
    pub(super) depth_bytes: usize,
    pub(super) depth_load: Option<DepthKey>,
    pub(super) colour_write: Option<(u32, u64)>,
    /// The retained colour image this pass renders in
    /// place in, taken out of the retained store so its
    /// own retirements cannot retire the surface it is
    /// composing; ownership returns to the caller.
    pub(super) adopt_colour: Option<vk::Image>,
}

/// Apply one pass's surface bookkeeping at submission, in
/// the order its finish applied it after the fence: the
/// in-place colour ownership transfer, the depth store
/// staging with its retirements, the load's touch, and
/// the colour write's retirements sparing the pass's own
/// staged depth. Retired images move to the graveyard
/// lists instead of destroying, so an in-flight submission
/// naming one keeps it alive until the chain drains; the
/// stores themselves already answer as the drained state
/// would. A refusal later in the chain discards the staged
/// stores and invalidates the named surfaces whole, exactly
/// as it did when the staging landed at the fence.
pub(super) fn register_pass<T>(
    pending: &mut DepthStore<T>,
    committed: &mut DepthStore<T>,
    sampled: &mut DepthStore<T>,
    retained: &mut RetainedTargets,
    retired_depth: &mut Vec<T>,
    retired_colour: &mut Vec<ColourImage>,
    registration: PassRegistration<T>,
) -> Option<ColourImage> {
    let PassRegistration {
        depth_store,
        depth_sample_store,
        depth_payload,
        stencil_addr,
        depth_bytes,
        depth_load,
        colour_write,
        adopt_colour,
    } = registration;
    let adopted = adopt_colour.and_then(|image| retained.take_gpu(image));
    let keep_pending = depth_store;
    let keep_sampled = depth_sample_store;
    let mut destroy = |old: T| retired_depth.push(old);
    let mut destroy_colour = |old: ColourImage| retired_colour.push(old);
    match (depth_store, depth_sample_store, depth_payload) {
        (Some(key), _, Some(payload)) => stage_depth(
            pending,
            committed,
            sampled,
            retained,
            key,
            stencil_addr,
            payload,
            depth_bytes,
            &mut destroy,
            &mut destroy_colour,
        ),
        (_, Some(key), Some(payload)) => {
            sampled.stage(key, stencil_addr, payload, depth_bytes, &mut destroy)
        }
        // A payload with no store key - an adopted depth
        // surface whose pass stores under neither key -
        // retires to the graveyard instead of dropping: the
        // image has no drop of its own, so dropping it here
        // would leak its handles, and destroying it now
        // would race the submission naming it.
        (_, _, Some(payload)) => destroy(payload),
        _ => {}
    }
    if let Some(key) = depth_load {
        pending.touch(&key);
        committed.touch(&key);
    }
    if let Some((addr, range)) = colour_write {
        colour_written(
            pending,
            committed,
            sampled,
            retained,
            addr,
            range,
            keep_pending,
            keep_sampled,
            &mut destroy,
            &mut destroy_colour,
        );
    }
    adopted
}

impl GxmSceneRenderer {
    /// Destroy every graveyard image, recycling colour and
    /// depth by shape. Callers drained the chain, waited the scene,
    /// or hold no flights, so nothing submitted names one.
    pub(super) fn flush_graveyard(&mut self) {
        if self.graveyard.depth.is_empty()
            && self.graveyard.colour.is_empty()
            && self.graveyard.textures.is_empty()
        {
            return;
        }
        let device = self.state.device.clone();
        let mut graveyard = std::mem::take(&mut self.graveyard);
        graveyard.flush(&device, &mut self.colour_pool, &mut self.depth_pool);
    }

    /// Evict each full cache's coldest entries at a
    /// chain or scene begin: no chain is in flight
    /// there, so the idle only waits work outside this
    /// renderer, never a pass planning behind it. The
    /// caches are independent - a full sampler cache
    /// never destroys a pipeline, nor the reverse. A
    /// device the caches do not belong to evicts
    /// nothing; the scene itself refuses by name when
    /// it plans against it.
    pub(super) fn evict_full_caches(
        &mut self,
        device: &Device,
    ) -> Result<(), VulkanError> {
        let evict_pipelines =
            eviction_count(self.state.pipelines.len(), PIPELINE_CACHE_CAP);
        let evict_samplers =
            eviction_count(self.state.samplers.len(), SAMPLER_CACHE_CAP);
        if self.state.device.handle() != device.handle().handle()
            || (evict_pipelines == 0 && evict_samplers == 0)
        {
            return Ok(());
        }
        let _queue = device.lock_queue();
        device.wait_idle()?;
        if evict_pipelines > 0 {
            let mut order: Vec<usize> = (0..self.state.pipelines.len()).collect();
            order.sort_by_key(|&index| self.state.pipelines[index].last_used);
            let evicted: std::collections::HashSet<usize> =
                order[..evict_pipelines].iter().copied().collect();
            let mut survivors = Vec::with_capacity(
                self.state.pipelines.len() - evict_pipelines,
            );
            for (index, pipeline) in self.state.pipelines.drain(..).enumerate() {
                if evicted.contains(&index) {
                    pipeline.destroy(device.handle());
                } else {
                    survivors.push(pipeline);
                }
            }
            self.state.pipelines = survivors;
            // The survivors renumber, so every held draw
            // state's pipeline index is stale whole.
            self.state.draw_states.clear();
            self.state.pipeline_index.clear();
            for (index, pipeline) in self.state.pipelines.iter().enumerate() {
                self.state
                    .pipeline_index
                    .entry(pipeline.key.index_hash())
                    .or_default()
                    .push(index);
            }
        }
        if evict_samplers > 0 {
            let mut order: Vec<usize> = (0..self.state.samplers.len()).collect();
            order.sort_by_key(|&index| self.state.samplers[index].2);
            let evicted: std::collections::HashSet<usize> =
                order[..evict_samplers].iter().copied().collect();
            let mut survivors =
                Vec::with_capacity(self.state.samplers.len() - evict_samplers);
            for (index, entry) in self.state.samplers.drain(..).enumerate() {
                if evicted.contains(&index) {
                    // SAFETY: idled above; nothing
                    // submitted uses the evicted samplers.
                    unsafe {
                        device.handle().destroy_sampler(entry.1, None);
                    }
                } else {
                    survivors.push(entry);
                }
            }
            self.state.samplers = survivors;
            // The survivors renumber, so the index is
            // rebuilt over their new places whole.
            self.state.sampler_index.clear();
            for (index, (key, _, _)) in self.state.samplers.iter().enumerate() {
                self.state.sampler_index.insert(*key, index);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn null_colour(width: u32, height: u32) -> ColourImage {
        ColourImage {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            present_view: vk::ImageView::null(),
            sample_views: [vk::ImageView::null(); 2],
            width,
            height,
            kind: ColourKind::Unorm8,
            sampleable: true,
            initialized: true,
        }
    }

    fn registration(
        depth_store: Option<(DepthKey, u32)>,
    ) -> PassRegistration<u32> {
        let (depth_store, depth_payload) = match depth_store {
            Some((key, payload)) => (Some(key), Some(payload)),
            None => (None, None),
        };
        PassRegistration {
            depth_store,
            depth_sample_store: None,
            depth_payload,
            stencil_addr: 0,
            depth_bytes: 256,
            depth_load: None,
            colour_write: None,
            adopt_colour: None,
        }
    }

    #[test]
    fn a_stored_depth_answers_the_next_load_and_sample_at_once() {
        // The hand-off that used to drain: pass one stores
        // depth, pass two loads it by its exact key and a
        // third samples its plane, all before any fence.
        let format = vk::Format::D32_SFLOAT_S8_UINT;
        let key = depth_key(0x4000, 8, 4, format);
        let mut pending = DepthStore::new();
        let mut committed = DepthStore::new();
        let mut sampled = DepthStore::new();
        let mut retained = RetainedTargets::new();
        let mut retired_depth = Vec::new();
        let mut retired_colour = Vec::new();
        register_pass(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            &mut retired_depth,
            &mut retired_colour,
            registration(Some((key, 11))),
        );
        assert_eq!(depth_load(&pending, &committed, &key), Some(&11));
        assert_eq!(
            depth_sample_lookup(
                &sampled,
                &pending,
                &committed,
                0x4000,
                8,
                4,
                DepthPlane::Depth
            )
            .map(|(source, _, payload)| (source, *payload)),
            Some((DepthSampleSource::Pending, 11))
        );
        // A load at another extent or format is another
        // surface, exactly as the drained lookup spelled it.
        assert_eq!(
            depth_load(&pending, &committed, &depth_key(0x4000, 4, 4, format)),
            None
        );
        assert_eq!(
            depth_load(
                &pending,
                &committed,
                &depth_key(0x4000, 8, 4, vk::Format::D16_UNORM)
            ),
            None
        );
        // The in-place hand-off: the loading pass takes the
        // surface out and registers it back under the same
        // key, and the next load still finds the one image.
        let payload = pending.take(&key).expect("staged store");
        let mut again = registration(Some((key, payload)));
        again.depth_load = Some(key);
        register_pass(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            &mut retired_depth,
            &mut retired_colour,
            again,
        );
        assert_eq!(depth_load(&pending, &committed, &key), Some(&11));
        assert!(retired_depth.is_empty());
        assert!(retired_colour.is_empty());
    }

    #[test]
    fn a_sampled_depth_answers_at_once_without_committing() {
        // A surface retained only for a later sample is
        // visible to that sample at once, and never becomes
        // a loadable hand-off.
        let key = depth_key(0x4000, 8, 4, vk::Format::D32_SFLOAT_S8_UINT);
        let mut pending = DepthStore::new();
        let mut committed = DepthStore::new();
        let mut sampled = DepthStore::new();
        let mut retained = RetainedTargets::new();
        let mut retired_depth = Vec::new();
        let mut retired_colour = Vec::new();
        let mut pass = registration(None);
        pass.depth_sample_store = Some(key);
        pass.depth_payload = Some(7);
        pass.stencil_addr = 0x8000;
        register_pass(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            &mut retired_depth,
            &mut retired_colour,
            pass,
        );
        assert_eq!(
            depth_sample_lookup(
                &sampled,
                &pending,
                &committed,
                0x8000,
                8,
                4,
                DepthPlane::Stencil
            )
            .map(|(source, _, payload)| (source, *payload)),
            Some((DepthSampleSource::Sampled, 7))
        );
        assert_eq!(depth_load(&pending, &committed, &key), None);
    }

    #[test]
    fn overlap_retirement_is_logical_at_once_and_physical_later() {
        // A colour write over retained colour and committed
        // depth retires both from lookup immediately, so
        // the next pass plans against the drained state,
        // while the images themselves wait in the graveyard
        // for the drain that proves them unnamed.
        let format = vk::Format::D32_SFLOAT_S8_UINT;
        let depth = depth_key(0x4000, 8, 4, format);
        let mut pending = DepthStore::new();
        let mut committed = DepthStore::new();
        let mut sampled = DepthStore::new();
        let mut retained = RetainedTargets::new();
        let mut retired_depth = Vec::new();
        let mut retired_colour = Vec::new();
        committed.record(depth, 0, 5, 256, &mut |_| {});
        let colour_key = TargetSurface {
            addr: 0x4000,
            width: 8,
            height: 4,
            stride_px: 8,
            format: 0,
            gamma: false,
        };
        retained.record(
            colour_key,
            Some(null_colour(8, 4)),
            None,
            128,
            &mut |_| {},
        );
        let mut pass = registration(None);
        pass.colour_write = Some((0x4000, 128));
        register_pass(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            &mut retired_depth,
            &mut retired_colour,
            pass,
        );
        assert_eq!(depth_load(&pending, &committed, &depth), None);
        assert!(retained.entries.is_empty());
        assert_eq!(retired_depth, vec![5]);
        assert_eq!(retired_colour.len(), 1);
    }

    #[test]
    fn a_depth_store_retires_colour_and_sampled_depth_at_once() {
        // The store is the later write over its planes: an
        // older retained colour and an older sampled surface
        // there stop answering the next pass at once, and
        // both images wait in the graveyard.
        let format = vk::Format::D32_SFLOAT_S8_UINT;
        let key = depth_key(0x4000, 8, 4, format);
        let mut pending = DepthStore::new();
        let mut committed = DepthStore::new();
        let mut sampled = DepthStore::new();
        let mut retained = RetainedTargets::new();
        let mut retired_depth = Vec::new();
        let mut retired_colour = Vec::new();
        sampled.stage(key, 0, 3, 256, &mut |_| {});
        retained.record(
            TargetSurface {
                addr: 0x4000,
                width: 8,
                height: 4,
                stride_px: 8,
                format: 0,
                gamma: false,
            },
            Some(null_colour(8, 4)),
            None,
            128,
            &mut |_| {},
        );
        register_pass(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            &mut retired_depth,
            &mut retired_colour,
            registration(Some((key, 9))),
        );
        assert_eq!(depth_load(&pending, &committed, &key), Some(&9));
        assert!(sampled.entries.is_empty());
        assert!(retained.entries.is_empty());
        assert_eq!(retired_depth, vec![3]);
        assert_eq!(retired_colour.len(), 1);
    }

    #[test]
    fn a_colour_write_spares_its_own_depth_store() {
        // Within one pass the depth store is the later
        // write, even where its planes overlap the colour
        // target; another pass's pending store under the
        // colour range retires.
        let format = vk::Format::D32_SFLOAT_S8_UINT;
        let own = depth_key(0x4000, 8, 4, format);
        let other = depth_key(0x4080, 8, 4, format);
        let mut pending = DepthStore::new();
        let mut committed = DepthStore::new();
        let mut sampled = DepthStore::new();
        let mut retained = RetainedTargets::new();
        let mut retired_depth = Vec::new();
        let mut retired_colour = Vec::new();
        pending.stage(other, 0, 4, 256, &mut |_| {});
        let mut pass = registration(Some((own, 9)));
        pass.colour_write = Some((0x4000, 256));
        register_pass(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            &mut retired_depth,
            &mut retired_colour,
            pass,
        );
        assert_eq!(depth_load(&pending, &committed, &own), Some(&9));
        assert_eq!(depth_load(&pending, &committed, &other), None);
        assert_eq!(retired_depth, vec![4]);
    }

    #[test]
    fn a_failed_drain_drops_its_flights_before_the_caller_destroys() {
        // The error path ordering the drain guarantees: a
        // flush or fence error drops every flight still held
        // - the drop that idles the device through the
        // flight's resources - before the error returns, so
        // the caller's recycle, invalidate and graveyard
        // flush can only run after that idle.
        use std::cell::RefCell;
        use std::rc::Rc;
        struct Flight(Rc<RefCell<Vec<&'static str>>>);
        impl Drop for Flight {
            fn drop(&mut self) {
                self.0.borrow_mut().push("idle");
            }
        }
        let order = Rc::new(RefCell::new(Vec::new()));
        let mut flights = vec![Flight(order.clone()), Flight(order.clone())];
        let result = idle_flights_on_error(&mut flights, |_| Err("fence"));
        assert_eq!(result, Err("fence"));
        assert!(flights.is_empty());
        order.borrow_mut().push("invalidate");
        assert_eq!(*order.borrow(), vec!["idle", "idle", "invalidate"]);
        // A drain that succeeds leaves its flights to the
        // drain itself, which empties them by finishing.
        let mut flights = vec![Flight(order.clone())];
        let result: Result<(), &str> = idle_flights_on_error(&mut flights, |_| Ok(()));
        assert_eq!(result, Ok(()));
        assert_eq!(flights.len(), 1);
    }

    #[test]
    fn a_payload_without_a_store_key_retires_instead_of_leaking() {
        // An adopted depth surface whose pass stores under
        // neither key still owns an image with no drop of
        // its own: registration retires it to the graveyard
        // list rather than dropping the handles.
        let mut pending = DepthStore::new();
        let mut committed = DepthStore::new();
        let mut sampled = DepthStore::new();
        let mut retained = RetainedTargets::new();
        let mut retired_depth = Vec::new();
        let mut retired_colour = Vec::new();
        let mut pass = registration(None);
        pass.depth_payload = Some(7);
        register_pass(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            &mut retired_depth,
            &mut retired_colour,
            pass,
        );
        assert_eq!(retired_depth, vec![7]);
        assert!(pending.entries.is_empty());
        assert!(sampled.entries.is_empty());
    }

    #[test]
    fn eviction_is_per_cache_and_amortised() {
        // Under either soft cap nothing evicts: the
        // logged shape, 96 pipelines held while sampler
        // spellings cross their cap, evicts samplers
        // alone and never recreates a pipeline.
        assert_eq!(eviction_count(96, PIPELINE_CACHE_CAP), 0);
        assert_eq!(eviction_count(SAMPLER_CACHE_CAP - 1, SAMPLER_CACHE_CAP), 0);
        assert_eq!(
            eviction_count(SAMPLER_CACHE_CAP, SAMPLER_CACHE_CAP),
            SAMPLER_CACHE_CAP / 4
        );
        assert_eq!(
            eviction_count(PIPELINE_CACHE_CAP, PIPELINE_CACHE_CAP),
            PIPELINE_CACHE_CAP / 4
        );
        // Growth past the cap inside one chain evicts
        // back to three quarters at the next begin.
        assert_eq!(
            eviction_count(PIPELINE_CACHE_CAP + 100, PIPELINE_CACHE_CAP),
            PIPELINE_CACHE_CAP / 4 + 100
        );
        // Creation may grow past the soft cap inside one
        // chain, bounded by the hard cap.
        assert!(PIPELINE_CACHE_HARD_CAP > PIPELINE_CACHE_CAP);
        assert!(SAMPLER_CACHE_HARD_CAP > SAMPLER_CACHE_CAP);
    }
}
