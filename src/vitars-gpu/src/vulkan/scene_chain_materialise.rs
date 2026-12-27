//! The CPU materialisations one chain scene may ask
//! for: retained colour bytes for substitution, the
//! same bytes for a composition seed, and an earlier
//! plane's guest bytes. Each flushes the recorded
//! flights first, so its copy queues behind the passes
//! it reads, and counts itself for the timing line.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::scene_depth_image::DepthImage;
use super::scene_depth_readback::read_plane_guest_bytes;
use super::scene_depth_store::DepthStore;
use super::scene_plan_surface::ColourRef;
use super::scene_plane_geometry::PlaneBytes;
use super::scene_plane_geometry::PlaneRequest;
use super::scene_readback::ReadbackPool;
use super::scene_readback::materialise_colour;
use super::scene_resources::InFlight;
use super::scene_resources::flush_flights;
use std::sync::Arc;

/// A CPU materialisation queues its copy on the same
/// queue, so the passes it reads must be submitted
/// first: flush the batch on demand, only then. The
/// wait is timed where the fence is, against the
/// reconstruction and clone substitution times itself.
pub(crate) fn colour_materialiser<'a>(
    device: &'a Device,
    flights: &'a std::cell::RefCell<Vec<(Option<usize>, InFlight)>>,
    readback: &'a std::cell::RefCell<ReadbackPool>,
    materialisations: &'a std::cell::Cell<u64>,
    mat_wait: &'a std::cell::Cell<std::time::Duration>,
) -> impl Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError> + 'a {
    move |colours: &[ColourRef]| {
        materialisations.set(materialisations.get() + colours.len() as u64);
        let started = std::time::Instant::now();
        let bytes = (|| {
            flush_flights(device, &mut flights.borrow_mut())?;
            materialise_colour(&mut readback.borrow_mut(), device, colours)
        })();
        mat_wait.set(mat_wait.get() + started.elapsed());
        bytes
    }
}

/// The seed's materialisations, counted by
/// site beside substitution's: same flush and
/// readback, outside the substitute split.
pub(crate) fn seed_materialiser<'a>(
    device: &'a Device,
    flights: &'a std::cell::RefCell<Vec<(Option<usize>, InFlight)>>,
    readback: &'a std::cell::RefCell<ReadbackPool>,
    materialisations: &'a std::cell::Cell<u64>,
    mat_seed: &'a std::cell::Cell<u64>,
) -> impl Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError> + 'a {
    move |colours: &[ColourRef]| {
        materialisations.set(materialisations.get() + colours.len() as u64);
        mat_seed.set(mat_seed.get() + colours.len() as u64);
        flush_flights(device, &mut flights.borrow_mut())?;
        materialise_colour(&mut readback.borrow_mut(), device, colours)
    }
}

/// Plane bytes cross on demand like colour bytes, from
/// the retained depth surface the writer left, timed
/// in the same wait substitution's colour crosses in.
pub(crate) fn plane_materialiser<'a>(
    device: &'a Device,
    flights: &'a std::cell::RefCell<Vec<(Option<usize>, InFlight)>>,
    readback: &'a std::cell::RefCell<ReadbackPool>,
    sampled_depth: &'a DepthStore<DepthImage>,
    pending_depth: &'a DepthStore<DepthImage>,
    committed_depth: &'a DepthStore<DepthImage>,
    materialisations: &'a std::cell::Cell<u64>,
    mat_wait: &'a std::cell::Cell<std::time::Duration>,
) -> impl Fn(&PlaneRequest<'_>) -> Result<Option<PlaneBytes>, VulkanError> + 'a {
    move |request: &PlaneRequest<'_>| {
        materialisations.set(materialisations.get() + 1);
        let started = std::time::Instant::now();
        let bytes = (|| {
            flush_flights(device, &mut flights.borrow_mut())?;
            read_plane_guest_bytes(
                &mut readback.borrow_mut(),
                device,
                sampled_depth,
                pending_depth,
                committed_depth,
                request,
            )
        })();
        mat_wait.set(mat_wait.get() + started.elapsed());
        bytes
    }
}
