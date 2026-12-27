//! Texture planning host: the renderer state the
//! texture, depth, seed, convert and sample sub-plans
//! drive, named as one seam. Recorded split of
//! `scene.rs` (the restructure's texture sub-plan
//! slice, `docs/vulkan-restructure.md`, gate 3).
//!
//! The sub-plans stand in the target tree
//! (`scene_texture_plan`, `scene_texture_hit`,
//! `scene_direct_plan`, `scene_convert_plan`,
//! `scene_depth_plan`, `scene_sample_plan`,
//! `scene_seed_plan` and the judgements they read).
//! What they cannot own yet is the state behind a
//! handful of steps, because that state still lives
//! in the old tree: the self-window sampled-surface
//! spelling, the retained colour and depth stores,
//! the auxiliary conversion pipeline caches and the
//! convert support judged at creation. Each is one
//! method here, called at exactly the point planning
//! always called it, so refusal precedence, cache
//! contents and bind order are unchanged. As those
//! owners move into the target tree, methods leave
//! this trait one by one; at the swap the trait
//! itself goes, and planning drives the renderer
//! state directly.

use std::cell::RefCell;

use ash::vk;
use vitars_platform::gpu::{GxmDraw, GxmTexture, RttTarget};

use super::Device;
use super::scene_aux::AuxShared;
use super::scene_convert_support::ConvertSupport;
use super::scene_draw_loop::DrawnRects;
use super::scene_gates::PlanResult;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_surface::{
    ColourConvertSpec, DepthKey, GuestDecodeSpec, GuestEncodeSpec, SampleBind,
};
use super::scene_plan_texture::TextureDedup;
use super::scene_sample_plan::{CachedDepthConvert, DepthSampleSource};
use super::texture_cache::{CachedTextureImage, TextureCache};

/// The renderer state the texture, depth, seed,
/// convert and sample sub-plans drive. Every method
/// is called at the one point planning always
/// reached it.
pub(crate) trait TexturePlanHost {
    /// Plan one texture binding through the
    /// self-window spelling, where it answers. The
    /// sampled-surface planning behind it stays with
    /// its owner.
    #[allow(clippy::too_many_arguments)]
    fn plan_texture_self_window(
        &mut self,
        device: &Device,
        target: &RttTarget,
        texture: &GxmTexture,
        cube_sampler: bool,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
        direct: Option<&SampleBind>,
        drawn: &DrawnRects,
        reader: &GxmDraw,
        keep_earlier: &mut bool,
    ) -> PlanResult<Option<usize>>;

    /// Whether a retained colour surface overlaps
    /// the guest range, claiming its unwritten bytes.
    fn retained_overlaps(&self, addr: u32, bytes: u64) -> bool;

    /// The retained texture cache a hit answers
    /// from and a miss charges.
    fn textures(&mut self) -> &mut TextureCache<CachedTextureImage>;

    /// One dedup or retained-cache hit, counted.
    fn note_texture_hit(&mut self);

    /// One miss, counted before its staging.
    fn note_texture_miss(&mut self);

    /// The staging bytes one miss uploaded, counted.
    fn note_texture_upload(&mut self, bytes: u64);

    /// Which GPU conversions the device carries,
    /// judged once at creation.
    fn convert_support(&self) -> ConvertSupport;

    /// The retained depth surface answering one
    /// plane sample: its store, key and image.
    fn depth_sample_lookup(
        &self,
        texture: &GxmTexture,
        plane: super::scene_plan_surface::DepthPlane,
    ) -> Option<(DepthSampleSource, DepthKey, vk::Image)>;

    /// Touch the retained depth surface a sample
    /// bound, in the store it stands in.
    fn touch_depth(&mut self, source: DepthSampleSource, key: &DepthKey);

    /// The cached depth conversion pipelines.
    fn depth_converts(&mut self) -> &mut Vec<CachedDepthConvert>;

    /// The auxiliary pipelines' shared objects.
    fn aux(&mut self) -> &RefCell<AuxShared>;

    /// The driver pipeline cache creations name.
    fn driver_cache(&self) -> vk::PipelineCache;

    /// One pipeline creation, counted.
    fn note_pipeline_created(&mut self);

    /// The cached colour conversion pipeline for
    /// one spec, by index. Its cache stays with the
    /// auxiliary families.
    fn colour_convert(&mut self, device: &Device, spec: ColourConvertSpec) -> PlanResult<usize>;

    /// The cached guest decode pipeline for one
    /// spec, by index.
    fn guest_decode(&mut self, device: &Device, spec: GuestDecodeSpec) -> PlanResult<usize>;

    /// The cached guest encode pipeline for one
    /// spec, by index.
    fn guest_encode(&mut self, device: &Device, spec: GuestEncodeSpec) -> PlanResult<usize>;

    /// The cached plane patch pipeline for one
    /// spec, by index.
    fn plane_patch(
        &mut self,
        device: &Device,
        spec: super::scene_plan_plane::PlanePatchSpec,
    ) -> PlanResult<usize>;
}
