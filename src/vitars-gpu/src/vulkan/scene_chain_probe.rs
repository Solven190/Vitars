//! Probing the conversion pipelines substitution may
//! bind: a pipeline is built at substitution, where a
//! full cache or a failed compile still leaves the CPU
//! reconstruction to answer the binding instead of
//! refusing the scene the reconstruction would have
//! drawn. Each probe counts the pipelines it created
//! for the chain timing line.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::scene_aux::AuxShared;
use super::scene_colour_convert::colour_convert_pipeline;
use super::scene_depth_image::DepthImage;
use super::scene_depth_readback::plane_source_image;
use super::scene_depth_store::DepthStore;
use super::scene_guest_decode::guest_decode_pipeline;
use super::scene_guest_encode::guest_encode_pipeline;
use super::scene_plan_plane::PlanePatchSpec;
use super::scene_plan_plane::PlaneSource;
use super::scene_plan_plane::PlaneWriter;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_surface::GuestDecodeSpec;
use super::scene_plan_surface::GuestEncodeSpec;
use super::scene_plane_patch::CachedPlanePatch;
use super::scene_plane_patch::plane_patch_pipeline;
use super::scene_record_host::CachedGuestEncode;
use super::scene_sample_plan::CachedColourConvert;
use super::scene_sample_plan::CachedGuestDecode;
use super::scene_shape_detail::note_once;
use super::translate::has_stencil;
use ash::vk;

/// A conversion pipeline is probed at
/// substitution, where a full cache or a failed
/// compile still leaves the CPU overlay to
/// answer the binding instead of refusing the
/// scene the overlay would have drawn.
pub(crate) fn convert_probe<'a>(
    converts: &'a mut Vec<CachedColourConvert>,
    aux: &'a std::cell::RefCell<AuxShared>,
    pipeline_cache: vk::PipelineCache,
    device: &'a Device,
    pipelines_created: &'a std::cell::Cell<u64>,
) -> impl FnMut(ColourConvertSpec) -> bool + 'a {
    move |spec: ColourConvertSpec| {
        let held = converts.len();
        let ready = colour_convert_pipeline(converts, aux, pipeline_cache, device, spec).is_ok();
        if converts.len() > held {
            pipelines_created.set(pipelines_created.get() + 1);
        }
        if !ready {
            note_once(format!(
                "conversion pipeline unavailable spec surface {:#x} colour_selector {}                          descriptor {:#x} descriptor_selector {} float_source {} src_offset {:?};                          CPU reconstruction answers",
                spec.surface_base,
                spec.colour_selector,
                spec.descriptor_base,
                spec.descriptor_selector,
                spec.float_source,
                spec.src_offset
            ));
        }
        ready
    }
}

/// The guest decode pipeline is probed the
/// same way, for the spellings no image
/// format spells whole.
pub(crate) fn decode_probe<'a>(
    decodes: &'a mut Vec<CachedGuestDecode>,
    aux: &'a std::cell::RefCell<AuxShared>,
    pipeline_cache: vk::PipelineCache,
    device: &'a Device,
    pipelines_created: &'a std::cell::Cell<u64>,
) -> impl FnMut(GuestDecodeSpec) -> bool + 'a {
    move |spec: GuestDecodeSpec| {
        let held = decodes.len();
        let ready = guest_decode_pipeline(decodes, aux, pipeline_cache, device, spec).is_ok();
        if decodes.len() > held {
            pipelines_created.set(pipelines_created.get() + 1);
        }
        if !ready {
            note_once(format!(
                "guest decode pipeline unavailable descriptor {:#x} selector {}; \
             CPU reconstruction answers",
                spec.base_format, spec.selector
            ));
        }
        ready
    }
}

/// The guest encode pipeline is probed the
/// same way, for a composite's packed writer.
pub(crate) fn encode_probe<'a>(
    encodes: &'a mut Vec<CachedGuestEncode>,
    aux: &'a std::cell::RefCell<AuxShared>,
    pipeline_cache: vk::PipelineCache,
    device: &'a Device,
    pipelines_created: &'a std::cell::Cell<u64>,
) -> impl FnMut(GuestEncodeSpec) -> bool + 'a {
    move |spec: GuestEncodeSpec| {
        let held = encodes.len();
        let ready = guest_encode_pipeline(encodes, aux, pipeline_cache, device, spec).is_ok();
        if encodes.len() > held {
            pipelines_created.set(pipelines_created.get() + 1);
        }
        if !ready {
            note_once(format!(
                "guest encode pipeline unavailable surface {:#x} colour_selector {} \
             float_source {}; CPU reconstruction answers",
                spec.surface_base, spec.colour_selector, spec.float_source
            ));
        }
        ready
    }
}

/// The retained depth image a mixed patch reads,
/// resolved where the CPU crossing resolves it,
/// with its patch pipeline probed here: no image,
/// a format the device cannot sample, or a
/// pipeline the cache cannot build leaves the
/// CPU mixed reconstruction to answer.
pub(crate) fn plane_source_probe<'a>(
    patches: &'a mut Vec<CachedPlanePatch>,
    aux: &'a std::cell::RefCell<AuxShared>,
    pipeline_cache: vk::PipelineCache,
    device: &'a Device,
    sampled_depth: &'a DepthStore<DepthImage>,
    pending_depth: &'a DepthStore<DepthImage>,
    committed_depth: &'a DepthStore<DepthImage>,
    pipelines_created: &'a std::cell::Cell<u64>,
) -> impl FnMut(&PlaneWriter, bool) -> Option<PlaneSource> + 'a {
    move |writer: &PlaneWriter, stencil: bool| {
        let (key, image) =
            plane_source_image(sampled_depth, pending_depth, committed_depth, writer)?;
        let format = vk::Format::from_raw(key.format);
        if writer.writes_stencil() && !has_stencil(format) {
            return None;
        }
        if !device
            .format_features(format)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
        {
            return None;
        }
        let spec = PlanePatchSpec {
            guest_format: writer.guest_format,
            stencil,
        };
        let held = patches.len();
        let ready = plane_patch_pipeline(patches, aux, pipeline_cache, device, spec).is_ok();
        if patches.len() > held {
            pipelines_created.set(pipelines_created.get() + 1);
        }
        if !ready {
            note_once(format!(
                "plane patch pipeline unavailable guest_format {:#x} stencil {}; \
             CPU reconstruction answers",
                writer.guest_format, stencil
            ));
            return None;
        }
        Some(PlaneSource { image, format })
    }
}
