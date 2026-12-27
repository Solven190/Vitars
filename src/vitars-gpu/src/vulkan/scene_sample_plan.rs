//! The cached conversion pipelines a sample plan names, and the depth sample shape, retention flags and retained lookup. Recorded split of `scene.rs` (the restructure's sample sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::scene_depth_store::DepthStore;
use super::scene_draw_shape::plane_writer;
use super::scene_overlay_cover::descriptor_tight_intersects_range;
use super::scene_plan_shape::draw_rasterises;
use super::scene_plan_shape::sample_scale_for_count;
use super::scene_plan_shape::scene_samples;
use super::scene_plan_shape::target_bytes;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_surface::DepthKey;
use super::scene_plan_surface::DepthPlane;
use super::scene_plan_surface::DepthSampleSpec;
use super::scene_plan_surface::GuestDecodeSpec;
use super::scene_target_spelling::descriptor_bytes;
use super::scene_texture_shape::texture_guest_bytes;
use super::surface_cache::ranges_overlap;
use ash::vk;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::RenderScene;
use vitars_platform::gpu::TexelSeam;

/// One cached colour-conversion pipeline, by spec: its
/// descriptor layout, module, layout, pipeline and the
/// single-attachment render pass it draws through. The
/// output is always RGBA8 UNORM; gamma samples it through
/// an sRGB view of the same texels.
pub(crate) struct CachedColourConvert {
    pub(crate) spec: ColourConvertSpec,
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) render_pass: vk::RenderPass,
}

impl CachedColourConvert {
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and
        // the pipeline was created on it by `colour_convert`. The
        // layouts, module and pass are shared auxiliary
        // entries and outlive it.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
        }
    }
}

/// One cached guest-decode pipeline, by spelling: its
/// descriptor layout, module, layout, pipeline and the
/// single-attachment render pass it draws through.
pub(crate) struct CachedGuestDecode {
    pub(crate) spec: GuestDecodeSpec,
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) render_pass: vk::RenderPass,
}

impl CachedGuestDecode {
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and
        // the pipeline was created on it by `guest_decode`. The
        // layouts, module and pass are shared auxiliary
        // entries and outlive it.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
        }
    }
}

/// One cached depth-conversion pipeline, by spec and output
/// format: its descriptor layout, module, layout, pipeline
/// and the single-attachment render pass it draws through.
pub(crate) struct CachedDepthConvert {
    pub(crate) spec: DepthSampleSpec,
    pub(crate) format: vk::Format,
    /// The source surface's sample count and whether the
    /// descriptor names its stored grid: both change the
    /// conversion shader's load.
    pub(crate) samples: u32,
    pub(crate) expand: bool,
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) render_pass: vk::RenderPass,
}

impl CachedDepthConvert {
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and
        // the pipeline was created on it by `depth_convert`. The
        // layouts, module and pass are shared auxiliary
        // entries and outlive it.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
        }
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
pub(crate) fn depth_sample_shape(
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
pub(crate) fn retain_depth_flags(scenes: &[RenderScene]) -> Vec<bool> {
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
        let extents: Option<[(u32, u32); 2]> = if scene.depth_addr == 0 && scene.stencil_addr == 0 {
            None
        } else {
            match scene.target.as_ref() {
                Some(target) => {
                    let (scale_x, scale_y) = sample_scale_for_count(scene_samples(target));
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
        if !flags[index]
            && let Some(writer) = plane_writer(scene)
        {
            flags[index] =
                later_mixed.iter().any(|texture| {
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
pub(crate) enum DepthSampleSource {
    Sampled,
    Pending,
    Committed,
}

/// The retained surface a plane sample names, by plane
/// address and exact extent, in newest-first store order.
pub(crate) fn depth_sample_lookup<'a, T>(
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
                DepthPlane::Depth => key.addr,
                DepthPlane::Stencil => entry.stencil_addr,
            };
            let (scale_x, scale_y) = sample_scale_for_count(key.samples);
            let raster = key.width == width && key.height == height;
            let stored = key.width.saturating_mul(scale_x) == width
                && key.height.saturating_mul(scale_y) == height;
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
