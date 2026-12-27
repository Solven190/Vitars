//! Finishing a submitted scene: waiting its fence and confirming
//! what submission registered, and draining every flight.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::frame::wait_fence;
use super::scene_live_state::idle_flights_on_error;
use super::scene_plan_surface::fix_alpha_not_stored;
use super::scene_renderer::GxmChainTarget;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_resource_pool::recycle_scene_resources;
use super::scene_resources::InFlight;
use super::scene_resources::SceneTexture;
use super::scene_resources::box_downscale_2x;
use super::scene_resources::flush_flights;
use super::scene_retained_colour::ColourImage;
use super::scene_retained_colour::LiveColour;
use super::texture_cache::CachedTextureImage;
use super::translate::ColourKind;
use vitars_platform::gpu::RenderScene;

impl GxmSceneRenderer {
    /// Wait one submitted scene's fence (unless the caller
    /// already waited every fence together) and confirm
    /// what submission already registered: texture uploads
    /// move into the retained cache, the retained colour
    /// hands on, and the readback crosses. Depth staging
    /// and retirements landed at submission, so nothing
    /// here re-stages or re-retires a surface a later pass
    /// already planned against.
    pub(crate) fn finish_scene(
        &mut self,
        device: &Device,
        flight: InFlight,
        waited: bool,
    ) -> Result<(Vec<u8>, Option<ColourImage>), VulkanError> {
        // Binding order is drop order reversed: on an
        // error return the resources idle the submission
        // before either colour guard destroys its image.
        let InFlight {
            mut adopted_colour,
            mut staged_colour,
            mut res,
            mut planned,
            colour_ref: _,
            readback_size,
            stats: _,
        } = flight;
        let d = device.handle().clone();
        // As `flush_flights`, for this one scene,
        // then its fence waited unless the chain
        // waited every fence together.
        res.commands.complete(device, waited)?;
        // The fence proves this scene done, so its uploads
        // move into the retained cache. Whatever they evict
        // waits in the graveyard: a later pass in the chain
        // may have planned a hit on the evicted image, and
        // only the chain's drain proves it unnamed. A scene
        // that failed before the fence retains nothing: its
        // uploads die with `res` as they always did.
        for (index, texture) in planned.textures.iter_mut().enumerate() {
            let Some(key) = texture.cache_key else {
                continue;
            };
            if texture.cached.is_some() {
                continue;
            }
            let SceneTexture {
                image,
                memory,
                view,
            } = res.textures[index];
            res.cached_textures[index] = true;
            let evicted = self.state.textures.insert(
                key,
                texture.source_len,
                texture.source_id.take(),
                texture.upload_bytes,
                CachedTextureImage {
                    image,
                    memory,
                    view,
                },
            );
            self.graveyard.textures.extend(evicted);
        }
        // The depth store, sampled retention and overlap
        // retirements registered at submission, before any
        // later pass planned; the fence only proves the GPU
        // work behind them done. A later refusal still
        // discards the staged stores uncommitted and
        // invalidates the named surfaces whole.
        // Only a pass the chain marked for the CPU reads
        // back; the rest hand their retained image on and
        // their pixels never cross.
        let mut pixels = if planned.readback {
            // SAFETY: the readback mapping is host-visible
            // and coherent, sized for the copy, and the
            // fence proves the copy finished.
            unsafe {
                std::slice::from_raw_parts(
                    res.ring.readback_mapped() as *const u8,
                    readback_size as usize,
                )
                .to_vec()
            }
        } else {
            Vec::new()
        };
        fix_alpha_not_stored(planned.guest_format, &mut pixels);
        if planned.scale > 1 && !pixels.is_empty() {
            // The scaled attachment box-resolves to the
            // guest extent: writeback, present and the
            // retained CPU surface all name that extent.
            pixels = box_downscale_2x(
                &pixels,
                planned.width / planned.scale,
                planned.height / planned.scale,
                planned.colour == ColourKind::Srgb8,
            );
        }
        let mut retained = staged_colour
            .image
            .take()
            .or_else(|| adopted_colour.image.take());
        if let Some(image) = &mut retained {
            image.initialized = true;
        }
        recycle_scene_resources(&d, &mut self.pooled, &mut self.convert_pool, res);
        self.state.spares.absorb_scene(&mut planned);
        if !waited {
            // A single scene waited its own fence, so the
            // graveyard empties here; a chain's drain does
            // it once every flight finished.
            self.flush_graveyard();
        }
        Ok((pixels, retained))
    }

    /// Wait every in-flight fence together, then finish the
    /// passes in submission order into their target entries
    /// and empty the graveyard the drain just proved
    /// unnamed. One wait for the chain instead of one a
    /// pass: the GPU runs the passes back to back while
    /// the CPU planned ahead, and only the chain's end, a
    /// refusal, or an error forces this early. On a flush,
    /// fence or finish error the flights still held drop -
    /// idling the device through their resources - before
    /// the error returns, so no caller recycles live colour,
    /// invalidates the chain or flushes the graveyard under
    /// a submission still naming those images.
    pub(crate) fn drain_flights(
        &mut self,
        device: &Device,
        flights: &mut Vec<(Option<usize>, InFlight)>,
        targets: &mut [GxmChainTarget],
        live: &mut [LiveColour],
    ) -> Result<(std::time::Duration, std::time::Duration), VulkanError> {
        let mut split = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        idle_flights_on_error(flights, |flights| -> Result<(), VulkanError> {
            split = self.drain_flights_waited(device, flights, targets, live)?;
            Ok(())
        })?;
        Ok(split)
    }

    /// Abandon a chain a refusal or an error cut short:
    /// earlier passes finish first, then the live colour
    /// recycles and the chain invalidates whole, in that
    /// order whether the drain itself failed or not, so
    /// no site can recycle or invalidate under a flight
    /// still naming those images. The drain's error
    /// returns for the caller to propagate or set aside
    /// behind the error that cut the chain short.
    pub(crate) fn abandon_chain(
        &mut self,
        device: &Device,
        flights: &mut Vec<(Option<usize>, InFlight)>,
        targets: &mut [GxmChainTarget],
        live: &mut [LiveColour],
        scenes: &[RenderScene],
    ) -> Result<(), VulkanError> {
        let drained = self.drain_flights(device, flights, targets, live);
        self.recycle_live(live);
        self.invalidate_chain(scenes);
        drained.map(|_| ())
    }

    /// The drain split for the timing line: fence wait
    /// against finish CPU, so a held chain proves whether
    /// its GPU work overlapped the guest frame.
    fn drain_flights_waited(
        &mut self,
        device: &Device,
        flights: &mut Vec<(Option<usize>, InFlight)>,
        targets: &mut [GxmChainTarget],
        live: &mut [LiveColour],
    ) -> Result<(std::time::Duration, std::time::Duration), VulkanError> {
        let finish_started = std::time::Instant::now();
        if flights.is_empty() {
            self.flush_graveyard();
            return Ok((std::time::Duration::ZERO, finish_started.elapsed()));
        }
        flush_flights(device, flights)?;
        // Only the last fence was submitted with the batch;
        // queue order proves every earlier pass done with it.
        let fence = flights
            .last()
            .expect("flights checked non-empty")
            .1
            .res
            .commands
            .fence();
        let fence_started = std::time::Instant::now();
        // The fence was submitted on this device and
        // has not been waited or reset since.
        wait_fence(device.handle(), fence)?;
        let fence_wait = fence_started.elapsed();
        for (index, flight) in flights.drain(..) {
            let (pixels, retained) = self.finish_scene(device, flight, true)?;
            // A depth-only flight names no target entry
            // and no live slot: its depth registered at
            // submission and nothing colour-shaped lands.
            if let Some(index) = index {
                if !pixels.is_empty() {
                    targets[index].rgba = pixels.into();
                    // A raw readback is the resolved picture,
                    // not the stored sample grid the live slot
                    // names: only materialised grid bytes may
                    // stand as its CPU image.
                    if !targets[index].raw_msaa {
                        live[index].cpu = Some(targets[index].rgba.clone());
                    }
                }
                live[index].owned = retained;
            }
        }
        self.flush_graveyard();
        Ok((fence_wait, finish_started.elapsed() - fence_wait))
    }
}
