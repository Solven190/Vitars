//! The present quad's recording, written from zero
//! for the refounded renderer: the retained picture
//! texture, its staging and vertex buffers, the
//! descriptor set, the linear sampler and the three
//! filter-variant pipelines, recorded into a swapchain
//! image or an offscreen target through the one
//! spelling. The quad is one triangle pair at one
//! depth, so its pipeline tests and writes no depth
//! and the pass it draws through carries no depth
//! attachment: a panel-sized depth clear and test
//! every present bought nothing a tile-based GPU
//! could skip.
//!
//! Lifetimes: the quad state is retained across
//! presents on the recorder, rewritten only after the
//! present fence proves the last submission naming it
//! finished. A picture whose identity the texture
//! already holds uploads nothing, so re-presenting a
//! retained frame pays only the quad. Pipelines cache
//! by target format and filter variant with viewport
//! and scissor dynamic, so a resize recreates no
//! pipeline; a filter the setting never names never
//! compiles. The simple filters share one shader
//! module with no FXAA or FSR body in it; those two
//! splice the shared tap and only their own body.

use ash::vk;
use vitars_platform::knobs::PresentFilter;

use super::super::present::{
    PresentPlan, filter_variant, picture_held_after, picture_uploads,
};
use super::{Recorder, RecorderError, colour_range};

/// The present-filter helpers the quad samples with,
/// spelled once and split by filter: a macro each because
/// `concat!` takes only literals, so each variant splices exactly
/// the pieces it needs into its own shader. The simple
/// filters (sharp bilinear, bilinear, nearest) splice none of
/// them, so their module carries no FXAA or FSR body for a
/// runtime branch to keep reachable; FXAA and FSR each splice
/// the shared tap plus only their own body.
macro_rules! present_tap_wgsl {
    () => {
        r#"
fn present_luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

fn present_tap(p: vec2<f32>, src: vec2<f32>, inv_src: vec2<f32>) -> vec4<f32> {
  let q = clamp(p, vec2<f32>(0.5), src - vec2<f32>(0.5));
  return textureSampleLevel(tex, samp, q * inv_src, 0.0);
}
"#
    };
}

macro_rules! present_fxaa_wgsl {
    () => {
        r#"
// FXAA over the source picture: luma edge search along the
// edge direction, blended only where the edge contrast clears
// the threshold, so flat areas and text interiors stay exact.
fn present_fxaa(p: vec2<f32>, src: vec2<f32>, inv_src: vec2<f32>) -> vec4<f32> {
  let c = present_tap(p, src, inv_src);
  let n = present_tap(p + vec2<f32>(0.0, -1.0), src, inv_src);
  let s = present_tap(p + vec2<f32>(0.0, 1.0), src, inv_src);
  let e = present_tap(p + vec2<f32>(1.0, 0.0), src, inv_src);
  let w = present_tap(p + vec2<f32>(-1.0, 0.0), src, inv_src);
  let ne = present_tap(p + vec2<f32>(1.0, -1.0), src, inv_src);
  let nw = present_tap(p + vec2<f32>(-1.0, -1.0), src, inv_src);
  let se = present_tap(p + vec2<f32>(1.0, 1.0), src, inv_src);
  let sw = present_tap(p + vec2<f32>(-1.0, 1.0), src, inv_src);
  let luma_c = present_luma(c.rgb);
  let luma_n = present_luma(n.rgb);
  let luma_s = present_luma(s.rgb);
  let luma_e = present_luma(e.rgb);
  let luma_w = present_luma(w.rgb);
  let luma_ne = present_luma(ne.rgb);
  let luma_nw = present_luma(nw.rgb);
  let luma_se = present_luma(se.rgb);
  let luma_sw = present_luma(sw.rgb);
  let luma_min = min(luma_c, min(min(luma_n, luma_s), min(luma_e, luma_w)));
  let luma_max = max(luma_c, max(max(luma_n, luma_s), max(luma_e, luma_w)));
  if (luma_max - luma_min < max(0.0312, luma_max * 0.125)) {
    return c;
  }
  var dir = vec2<f32>(
    -((luma_nw + luma_ne) - (luma_sw + luma_se)),
    (luma_nw + luma_sw) - (luma_ne + luma_se));
  let dir_reduce = max((luma_nw + luma_ne + luma_sw + luma_se) * 0.03125, 0.0078125);
  let rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + dir_reduce);
  dir = clamp(dir * rcp, vec2<f32>(-8.0), vec2<f32>(8.0));
  let a = 0.5 * (present_tap(p - dir / 6.0, src, inv_src) + present_tap(p + dir / 6.0, src, inv_src));
  let b = a * 0.5 + 0.25 * (present_tap(p - dir * 0.5, src, inv_src) + present_tap(p + dir * 0.5, src, inv_src));
  let luma_b = present_luma(b.rgb);
  if (luma_b < luma_min || luma_b > luma_max) {
    return vec4<f32>(a.rgb, c.a);
  }
  return vec4<f32>(b.rgb, c.a);
}
"#
    };
}

macro_rules! present_fsr_wgsl {
    () => {
        r#"
fn present_kernel(x: f32) -> f32 {
  let a = abs(x);
  if (a < 1.0) {
    return ((1.5 * a - 2.5) * a) * a + 1.0;
  }
  if (a < 2.0) {
    return (((-0.5 * a + 2.5) * a - 4.0) * a) + 2.0;
  }
  return 0.0;
}

// FSR upscaling in one pass, in the FSR 1 shape: edge adaptive
// reconstruction (EASU) over the twelve texels around the
// output pixel, its kernel stretched along the local edge so
// reconstruction follows the edge instead of crossing it, then
// contrast adaptive sharpening (RCAS) whose strength falls as
// local contrast rises. The result is clamped to the tap
// range, so sharpening cannot ring past the source colours
// and a flat area comes back exact.
fn present_fsr(p: vec2<f32>, src: vec2<f32>, inv_src: vec2<f32>) -> vec4<f32> {
  let base = floor(p - vec2<f32>(0.5));
  let offs = array<vec2<f32>, 12>(
    vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0),
    vec2<f32>(-1.0, 0.0), vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0), vec2<f32>(2.0, 0.0),
    vec2<f32>(-1.0, 1.0), vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 1.0), vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, 2.0), vec2<f32>(1.0, 2.0));
  var taps: array<vec4<f32>, 12>;
  var lumas: array<f32, 12>;
  for (var i = 0u; i < 12u; i++) {
    taps[i] = present_tap(base + offs[i] + vec2<f32>(0.5), src, inv_src);
    lumas[i] = present_luma(taps[i].rgb);
  }
  let grad = vec2<f32>(
    ((lumas[4] + lumas[8]) - (lumas[3] + lumas[7])) * 0.5
      + ((lumas[5] + lumas[9]) - (lumas[2] + lumas[6])) * 0.125,
    ((lumas[7] + lumas[8]) - (lumas[3] + lumas[4])) * 0.5
      + ((lumas[10] + lumas[11]) - (lumas[0] + lumas[1])) * 0.125);
  let grad_len = length(grad);
  var normal = vec2<f32>(0.0, 1.0);
  if (grad_len > 0.00001) {
    normal = grad / grad_len;
  }
  let edge = vec2<f32>(-normal.y, normal.x);
  let stretch = mix(1.0, 0.45, clamp(grad_len * 2.0, 0.0, 1.0));
  var sum = vec3<f32>(0.0);
  var wsum = 0.0;
  var lo = taps[3].rgb;
  var hi = taps[3].rgb;
  for (var i = 0u; i < 12u; i++) {
    let d = base + offs[i] + vec2<f32>(0.5) - p;
    let w = present_kernel(dot(d, normal))
      * present_kernel(dot(d, edge) * stretch);
    sum += taps[i].rgb * w;
    wsum += w;
    lo = min(lo, taps[i].rgb);
    hi = max(hi, taps[i].rgb);
  }
  var col = clamp(sum / max(wsum, 0.00001), lo, hi);
  let c = present_tap(p, src, inv_src);
  let cross = 0.25 * (present_tap(p + vec2<f32>(0.0, -1.0), src, inv_src)
    + present_tap(p + vec2<f32>(0.0, 1.0), src, inv_src)
    + present_tap(p + vec2<f32>(1.0, 0.0), src, inv_src)
    + present_tap(p + vec2<f32>(-1.0, 0.0), src, inv_src));
  let contrast = present_luma(hi) - present_luma(lo);
  let amp = 0.3 * clamp(1.0 - contrast * 1.5, 0.0, 1.0);
  col = clamp(col + (c.rgb - cross.rgb) * amp, lo, hi);
  return vec4<f32>(col, c.a);
}
"#
    };
}

macro_rules! quad_head_wgsl {
    () => {
        "
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
struct PresentPush { params: vec4<f32>, scale: vec4<f32> }
var<immediate> push: PresentPush;
struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}
@vertex
fn vs_main(@location(0) position: vec3<f32>, @location(1) uv: vec2<f32>) -> VertexOut {
    var out: VertexOut;
    out.position = vec4<f32>(position, 1.0);
    out.uv = uv;
    return out;
}
"
    };
}

macro_rules! quad_fragment_wgsl {
    () => {
        "
@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let src = max(push.params.xy, vec2<f32>(1.0));
    let texel = uv * src;
"
    };
}

/// The simple filters: mode 1 is plain bilinear at
/// the quad's own uv, mode 2 snaps to the centre of
/// the texel this pixel falls in (the linear sampler
/// then returns that texel whole), and mode 0 is the
/// sharp-bilinear seam sample: inside a texel its
/// exact colour stands, across a seam the sample
/// slides over exactly one output pixel. The pushed
/// scale is the inverse footprint capped at one texel
/// a pixel; zero names the derivative fallback.
const QUAD_SIMPLE_WGSL: &str = concat!(
    quad_head_wgsl!(),
    quad_fragment_wgsl!(),
    "
    var sample_uv = uv;
    if (push.params.z > 1.5) {
        sample_uv = (floor(texel) + vec2<f32>(0.5)) * push.scale.zw;
    } else if (push.params.z > 0.5) {
        sample_uv = uv;
    } else if (push.scale.x > 0.0) {
        let seam = floor(texel + vec2<f32>(0.5));
        let offset = clamp((texel - seam) * push.scale.xy, vec2<f32>(-0.5), vec2<f32>(0.5));
        sample_uv = (seam + offset) * push.scale.zw;
    } else {
        let seam = floor(texel + vec2<f32>(0.5));
        let dx = dpdx(texel);
        let dy = dpdy(texel);
        let footprint = vec2<f32>(
            length(vec2<f32>(dx.x, dy.x)),
            length(vec2<f32>(dx.y, dy.y)),
        );
        let scale = clamp(footprint, vec2<f32>(1e-6), vec2<f32>(1.0));
        let offset = clamp((texel - seam) / scale, vec2<f32>(-0.5), vec2<f32>(0.5));
        sample_uv = (seam + offset) * push.scale.zw;
    }
    let c = textureSampleLevel(tex, samp, sample_uv, 0.0);
    return vec4<f32>(clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"
);

/// FXAA over the source texels at this pixel's
/// centre, so a turned or mirrored quad filters the
/// same picture.
const QUAD_FXAA_WGSL: &str = concat!(
    quad_head_wgsl!(),
    present_tap_wgsl!(),
    present_fxaa_wgsl!(),
    quad_fragment_wgsl!(),
    "
    let c = present_fxaa(texel, src, push.scale.zw);
    return vec4<f32>(clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"
);

/// FSR reconstruction over the source texels at this
/// pixel's centre, so a turned or mirrored quad
/// filters the same picture.
const QUAD_FSR_WGSL: &str = concat!(
    quad_head_wgsl!(),
    present_tap_wgsl!(),
    present_fsr_wgsl!(),
    quad_fragment_wgsl!(),
    "
    let c = present_fsr(texel, src, push.scale.zw);
    return vec4<f32>(clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"
);

fn quad_wgsl(filter: PresentFilter) -> &'static str {
    [QUAD_SIMPLE_WGSL, QUAD_FXAA_WGSL, QUAD_FSR_WGSL][filter_variant(filter)]
}

/// Bytes per packed quad vertex: three position
/// floats then two uv floats.
const QUAD_VERTEX_BYTES: u64 = 20;

/// One cached quad pipeline: the target format and
/// filter variant it was built for, with its layout
/// and module. Viewport and scissor are dynamic, so
/// no extent stands in the key.
struct QuadPipeline {
    format: vk::Format,
    variant: usize,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

/// The retained present quad: everything one picture
/// present names, kept across presents.
pub(super) struct PresentQuad {
    set_layout: vk::DescriptorSetLayout,
    sampler: vk::Sampler,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    vertex_buffer: vk::Buffer,
    vertex_memory: vk::DeviceMemory,
    vertex_capacity: u64,
    vertex_mapped: usize,
    texture: vk::Image,
    texture_memory: vk::DeviceMemory,
    texture_view: vk::ImageView,
    texture_extent: (u32, u32),
    staging: vk::Buffer,
    staging_memory: vk::DeviceMemory,
    staging_capacity: u64,
    staging_mapped: usize,
    held: Option<u64>,
    pipelines: Vec<QuadPipeline>,
    uploads: u64,
    pub(super) presents: u64,
    pub(super) final_presents: u64,
}

impl Recorder {
    /// Quad presents recorded, uploads among them, and
    /// pipelines cached: the present ledger the summary
    /// spells.
    pub fn present_counts(&self) -> (u64, u64, usize) {
        match &self.present_quad {
            Some(quad) => (quad.presents, quad.uploads, quad.pipelines.len()),
            None => (0, 0, 0),
        }
    }

    /// Judge and stage one picture for the quad:
    /// retained objects created or grown where the
    /// shape changed, vertices and staging rewritten,
    /// the descriptor naming the retained texture.
    /// The caller waited the present fence, so nothing
    /// submitted reads what this rewrites. Answers
    /// whether the picture uploads in the recording.
    pub(super) fn prepare_present_quad(
        &mut self,
        plan: &PresentPlan,
        picture_rgba: &[u8],
        picture: Option<u64>,
    ) -> Result<bool, RecorderError> {
        if self.present_quad.is_none() {
            self.present_quad = Some(self.create_present_quad(plan.source)?);
        }
        if self.present_quad.as_ref().expect("quad").texture_extent != plan.source {
            self.recreate_present_texture(plan.source)?;
        }
        // Judged after any recreation, which holds
        // nothing: a same-named picture at a new size
        // uploads into the new texture whole.
        let held = self.present_quad.as_ref().expect("quad").held;
        let upload = picture_uploads(held, picture);
        self.write_present_vertices(plan)?;
        if upload {
            self.ensure_present_staging(picture_rgba)?;
        }
        let view = self.present_quad.as_ref().expect("quad").texture_view;
        self.bind_present_view(view);
        Ok(upload)
    }

    pub(super) fn write_present_vertices(&mut self, plan: &PresentPlan) -> Result<(), RecorderError> {
        let mut vertices = Vec::with_capacity(plan.vertices.len() * QUAD_VERTEX_BYTES as usize);
        for vertex in &plan.vertices {
            for value in vertex.position.into_iter().chain(vertex.uv) {
                vertices.extend_from_slice(&value.to_le_bytes());
            }
        }
        self.ensure_present_vertices(&vertices)
    }

    pub(super) fn bind_present_view(&self, view: vk::ImageView) {
        let quad = self.present_quad.as_ref().expect("quad");
        let image_info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let sampler_info = [vk::DescriptorImageInfo::default().sampler(quad.sampler)];
        // SAFETY: the writes outlive the call and the set
        // is not in use; the caller waited the fence.
        unsafe {
            self.device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(quad.set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&image_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(quad.set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&sampler_info),
                ],
                &[],
            );
        }
    }

    /// Settle the retained picture identity after a
    /// cycle, as `present` judges it.
    pub(super) fn finish_present_picture(
        &mut self,
        picture: Option<u64>,
        uploaded: bool,
        outcome: Option<super::super::present::PresentOutcome>,
    ) {
        if let Some(quad) = &mut self.present_quad {
            quad.held = picture_held_after(quad.held, picture, uploaded, outcome);
            if outcome.is_some() {
                quad.presents += 1;
                // An upload counts where its cycle
                // presented; a refused or out-of-date
                // cycle submitted no upload to count.
                if uploaded
                    && matches!(
                        outcome,
                        Some(
                            super::super::present::PresentOutcome::Presented
                                | super::super::present::PresentOutcome::Suboptimal
                        )
                    )
                {
                    quad.uploads += 1;
                }
            }
        }
    }

    pub(super) fn create_present_quad(&self, source: (u32, u32)) -> Result<PresentQuad, RecorderError> {
        let set_layout = unsafe {
            self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(1)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                ]),
                None,
            )
        }?;
        // From here a failure destroys what stands, so
        // a refused creation leaks nothing.
        let built = (|| -> Result<PresentQuad, RecorderError> {
            // Linear both ways, clamped: sharp bilinear
            // sits on texel centres inside a texel and
            // crosses a seam over one output pixel,
            // which the linear sampler blends; nearest
            // snaps to a centre, which it returns whole.
            let sampler = unsafe {
                self.device.create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
                    None,
                )
            }?;
            let pool = match unsafe {
                self.device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&[
                            vk::DescriptorPoolSize {
                                ty: vk::DescriptorType::SAMPLED_IMAGE,
                                descriptor_count: 1,
                            },
                            vk::DescriptorPoolSize {
                                ty: vk::DescriptorType::SAMPLER,
                                descriptor_count: 1,
                            },
                        ]),
                    None,
                )
            } {
                Ok(pool) => pool,
                Err(why) => {
                    unsafe { self.device.destroy_sampler(sampler, None) };
                    return Err(why.into());
                }
            };
            let set = match unsafe {
                self.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[set_layout]),
                )
            } {
                Ok(sets) => sets[0],
                Err(why) => {
                    unsafe {
                        self.device.destroy_descriptor_pool(pool, None);
                        self.device.destroy_sampler(sampler, None);
                    }
                    return Err(why.into());
                }
            };
            let (texture, texture_memory, texture_view) =
                match self.present_texture(source) {
                    Ok(texture) => texture,
                    Err(why) => {
                        unsafe {
                            self.device.destroy_descriptor_pool(pool, None);
                            self.device.destroy_sampler(sampler, None);
                        }
                        return Err(why);
                    }
                };
            Ok(PresentQuad {
                set_layout,
                sampler,
                pool,
                set,
                vertex_buffer: vk::Buffer::null(),
                vertex_memory: vk::DeviceMemory::null(),
                vertex_capacity: 0,
                vertex_mapped: 0,
                texture,
                texture_memory,
                texture_view,
                texture_extent: source,
                staging: vk::Buffer::null(),
                staging_memory: vk::DeviceMemory::null(),
                staging_capacity: 0,
                staging_mapped: 0,
                held: None,
                pipelines: Vec::new(),
                uploads: 0,
                presents: 0,
                final_presents: 0,
            })
        })();
        if built.is_err() {
            unsafe { self.device.destroy_descriptor_set_layout(set_layout, None) };
        }
        built
    }

    fn present_texture(
        &self,
        source: (u32, u32),
    ) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), RecorderError> {
        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D {
                        width: source.0,
                        height: source.1,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }?;
        let memory = match self.allocate(
            unsafe { self.device.get_image_memory_requirements(image) },
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) {
            Ok(memory) => memory,
            Err(why) => {
                unsafe { self.device.destroy_image(image, None) };
                return Err(why);
            }
        };
        if let Err(why) = unsafe { self.device.bind_image_memory(image, memory, 0) } {
            unsafe {
                self.device.destroy_image(image, None);
                self.free_allocation(memory);
            }
            return Err(why.into());
        }
        let view = match unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(colour_range()),
                None,
            )
        } {
            Ok(view) => view,
            Err(why) => {
                unsafe {
                    self.device.destroy_image(image, None);
                    self.free_allocation(memory);
                }
                return Err(why.into());
            }
        };
        Ok((image, memory, view))
    }

    fn recreate_present_texture(&mut self, source: (u32, u32)) -> Result<(), RecorderError> {
        let (texture, memory, view) = self.present_texture(source)?;
        let (old_view, old_texture, old_memory) = {
            let quad = self.present_quad.as_mut().expect("quad");
            let old = (quad.texture_view, quad.texture, quad.texture_memory);
            quad.texture = texture;
            quad.texture_memory = memory;
            quad.texture_view = view;
            quad.texture_extent = source;
            quad.held = None;
            old
        };
        // The caller waited the present fence, so the
        // old texture names nothing submitted.
        unsafe {
            self.device.destroy_image_view(old_view, None);
            self.device.destroy_image(old_texture, None);
        }
        self.free_allocation(old_memory);
        Ok(())
    }

    fn ensure_present_vertices(&mut self, bytes: &[u8]) -> Result<(), RecorderError> {
        if (bytes.len() as u64) > self.present_quad.as_ref().expect("quad").vertex_capacity {
            // The replacement stands before the old
            // buffer dies, so a failed growth leaves
            // the retained buffer and its capacity
            // naming each other still.
            let capacity = (bytes.len() as u64).next_power_of_two().max(4096);
            let (buffer, memory, mapped) =
                self.host_buffer(capacity, vk::BufferUsageFlags::VERTEX_BUFFER)?;
            let old = {
                let quad = self.present_quad.as_mut().expect("quad");
                let old = (quad.vertex_buffer, quad.vertex_memory, quad.vertex_mapped);
                quad.vertex_buffer = buffer;
                quad.vertex_memory = memory;
                quad.vertex_capacity = capacity;
                quad.vertex_mapped = mapped;
                old
            };
            if old.0 != vk::Buffer::null() {
                if old.2 != 0 {
                    unsafe { self.device.unmap_memory(old.1) };
                }
                unsafe { self.device.destroy_buffer(old.0, None) };
                self.free_allocation(old.1);
            }
        }
        let quad = self.present_quad.as_ref().expect("quad");
        let (mapped, memory) = (quad.vertex_mapped, quad.vertex_memory);
        self.write_host(mapped, memory, bytes)
    }


    fn ensure_present_staging(&mut self, bytes: &[u8]) -> Result<(), RecorderError> {
        if (bytes.len() as u64) > self.present_quad.as_ref().expect("quad").staging_capacity {
            // The replacement stands before the old
            // buffer dies, so a failed growth leaves
            // the retained buffer and its capacity
            // naming each other still.
            let capacity = (bytes.len() as u64).next_power_of_two().max(4096);
            let (buffer, memory, mapped) =
                self.host_buffer(capacity, vk::BufferUsageFlags::TRANSFER_SRC)?;
            let old = {
                let quad = self.present_quad.as_mut().expect("quad");
                let old = (quad.staging, quad.staging_memory, quad.staging_mapped);
                quad.staging = buffer;
                quad.staging_memory = memory;
                quad.staging_capacity = capacity;
                quad.staging_mapped = mapped;
                old
            };
            if old.0 != vk::Buffer::null() {
                if old.2 != 0 {
                    unsafe { self.device.unmap_memory(old.1) };
                }
                unsafe { self.device.destroy_buffer(old.0, None) };
                self.free_allocation(old.1);
            }
        }
        let quad = self.present_quad.as_ref().expect("quad");
        let (mapped, memory) = (quad.staging_mapped, quad.staging_memory);
        self.write_host(mapped, memory, bytes)
    }


    /// The cached pipeline for this target format and
    /// filter, built on first use against `pass`.
    fn present_pipeline(
        &mut self,
        format: vk::Format,
        pass: vk::RenderPass,
        filter: PresentFilter,
    ) -> Result<(vk::Pipeline, vk::PipelineLayout), RecorderError> {
        let variant = filter_variant(filter);
        if let Some(cached) = self
            .present_quad
            .as_ref()
            .expect("quad")
            .pipelines
            .iter()
            .find(|cached| cached.format == format && cached.variant == variant)
        {
            return Ok((cached.pipeline, cached.layout));
        }
        // One module both stages, translated whole,
        // the spelling the proven quad's words take.
        let words = quad_spirv(quad_wgsl(filter))?;
        let module = unsafe {
            self.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&words),
                None,
            )
        }?;
        let set_layout = self.present_quad.as_ref().expect("quad").set_layout;
        let layout = match unsafe {
            self.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[set_layout])
                    .push_constant_ranges(&[vk::PushConstantRange::default()
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                        .offset(0)
                        .size(32)]),
                None,
            )
        } {
            Ok(layout) => layout,
            Err(why) => {
                unsafe { self.device.destroy_shader_module(module, None) };
                return Err(why.into());
            }
        };
        let bindings = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(QUAD_VERTEX_BYTES as u32)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let attributes = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(12),
        ];
        let created = unsafe {
            self.device.create_graphics_pipelines(
                self.driver_pipeline_cache,
                &[vk::GraphicsPipelineCreateInfo::default()
                    .stages(&[
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::VERTEX)
                            .module(module)
                            .name(c"vs_main"),
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::FRAGMENT)
                            .module(module)
                            .name(c"fs_main"),
                    ])
                    .vertex_input_state(
                        &vk::PipelineVertexInputStateCreateInfo::default()
                            .vertex_binding_descriptions(&bindings)
                            .vertex_attribute_descriptions(&attributes),
                    )
                    .input_assembly_state(
                        &vk::PipelineInputAssemblyStateCreateInfo::default()
                            .topology(vk::PrimitiveTopology::TRIANGLE_LIST),
                    )
                    .viewport_state(
                        &vk::PipelineViewportStateCreateInfo::default()
                            .viewport_count(1)
                            .scissor_count(1),
                    )
                    .dynamic_state(
                        &vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[
                            vk::DynamicState::VIEWPORT,
                            vk::DynamicState::SCISSOR,
                        ]),
                    )
                    .rasterization_state(
                        &vk::PipelineRasterizationStateCreateInfo::default()
                            .polygon_mode(vk::PolygonMode::FILL)
                            .cull_mode(vk::CullModeFlags::NONE)
                            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                            .line_width(1.0),
                    )
                    .multisample_state(
                        &vk::PipelineMultisampleStateCreateInfo::default()
                            .rasterization_samples(vk::SampleCountFlags::TYPE_1),
                    )
                    .depth_stencil_state(
                        &vk::PipelineDepthStencilStateCreateInfo::default()
                            .depth_test_enable(false)
                            .depth_write_enable(false),
                    )
                    .color_blend_state(
                        &vk::PipelineColorBlendStateCreateInfo::default().attachments(&[
                            vk::PipelineColorBlendAttachmentState::default()
                                .blend_enable(false)
                                .color_write_mask(vk::ColorComponentFlags::RGBA),
                        ]),
                    )
                    .layout(layout)
                    .render_pass(pass)],
                None,
            )
        };
        // The module dies once the pipeline stands,
        // or with the layout where creation failed.
        unsafe { self.device.destroy_shader_module(module, None) };
        let pipeline = match created {
            Ok(pipelines) => pipelines[0],
            Err((pipelines, why)) => {
                unsafe {
                    for pipeline in pipelines {
                        if pipeline != vk::Pipeline::null() {
                            self.device.destroy_pipeline(pipeline, None);
                        }
                    }
                    self.device.destroy_pipeline_layout(layout, None);
                }
                return Err(why.into());
            }
        };
        self.note_pipeline_created();
        self.present_quad
            .as_mut()
            .expect("quad")
            .pipelines
            .push(QuadPipeline {
                format,
                variant,
                layout,
                pipeline,
            });
        Ok((pipeline, layout))
    }

    /// Record the quad into a begun command buffer:
    /// upload where judged, clear the target, draw.
    /// The caller owns submission and the pass's final
    /// layout names where the image rests after.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_present_quad(
        &mut self,
        command: vk::CommandBuffer,
        pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        extent: (u32, u32),
        format: vk::Format,
        plan: &PresentPlan,
        upload: bool,
    ) -> Result<(), RecorderError> {
        self.judge_whole_viewport("present.quad", extent.0, extent.1)?;
        let (pipeline, layout) = self.present_pipeline(format, pass, plan.filter)?;
        let quad = self.present_quad.as_ref().expect("quad");
        let barrier = |image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range())
        };
        // SAFETY: recording on the live command buffer;
        // every resource named outlives the submission
        // through the retained quad and its target.
        unsafe {
            if upload {
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier(
                        quad.texture,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    )
                    .src_access_mask(vk::AccessFlags::HOST_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
                );
                self.device.cmd_copy_buffer_to_image(
                    command,
                    quad.staging,
                    quad.texture,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: plan.source.0,
                            height: plan.source.1,
                            depth: 1,
                        })],
                );
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier(
                        quad.texture,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    )
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                );
            }
            self.device.cmd_begin_render_pass(
                command,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: extent.0,
                            height: extent.1,
                        },
                    })
                    .clear_values(&[vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: plan.clear,
                        },
                    }]),
                vk::SubpassContents::INLINE,
            );
            self.device.cmd_set_viewport(
                command,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: extent.0 as f32,
                    height: extent.1 as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            self.device.cmd_set_scissor(
                command,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: extent.0,
                        height: extent.1,
                    },
                }],
            );
            self.device
                .cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
            self.device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &[quad.set],
                &[],
            );
            self.device
                .cmd_bind_vertex_buffers(command, 0, &[quad.vertex_buffer], &[0]);
            let mut push = [0u8; 32];
            for (at, word) in plan.words.into_iter().enumerate() {
                push[at * 4..at * 4 + 4].copy_from_slice(&word.to_ne_bytes());
            }
            self.device.cmd_push_constants(
                command,
                layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                &push,
            );
            self.device
                .cmd_draw(command, plan.vertices.len() as u32, 1, 0, 0);
            self.device.cmd_end_render_pass(command);
        }
        Ok(())
    }

    /// Record a clear through the colour-only pass.
    pub(super) fn record_present_clear(
        &self,
        command: vk::CommandBuffer,
        pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        extent: (u32, u32),
        clear: [f32; 4],
    ) {
        // SAFETY: recording on the live command buffer;
        // the pass and framebuffer outlive the submission
        // through their owner.
        unsafe {
            self.device.cmd_begin_render_pass(
                command,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: extent.0,
                            height: extent.1,
                        },
                    })
                    .clear_values(&[vk::ClearValue {
                        color: vk::ClearColorValue { float32: clear },
                    }]),
                vk::SubpassContents::INLINE,
            );
            self.device.cmd_end_render_pass(command);
        }
    }

    /// on entry, stored, left in `final_layout`. The
    /// entry dependency orders the clear after the
    /// acquire semaphore's wait stage on a swapchain,
    /// so the GPU cannot clear an image still displayed.
    /// An offscreen pass also carries its exit: the
    /// copy out reads what the quad wrote, and without
    /// that dependency the copy can race a heavy
    /// filter's fragment writes.
    pub(super) fn present_pass(
        &self,
        format: vk::Format,
        final_layout: vk::ImageLayout,
    ) -> Result<vk::RenderPass, RecorderError> {
        let attachments = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(final_layout)];
        let colour_refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colour_refs)];
        let mut dependencies = vec![vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];
        if final_layout == vk::ImageLayout::TRANSFER_SRC_OPTIMAL {
            dependencies.push(
                vk::SubpassDependency::default()
                    .src_subpass(0)
                    .dst_subpass(vk::SUBPASS_EXTERNAL)
                    .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
            );
        }
        // SAFETY: the create info and everything it
        // borrows outlive the call.
        Ok(unsafe {
            self.device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpasses)
                    .dependencies(&dependencies),
                None,
            )
        }?)
    }

    /// Destroy the retained quad. The caller idled
    /// the device first.
    pub(super) fn destroy_present_quad(&mut self) {
        if let Some(quad) = self.present_quad.take() {
            unsafe {
                for cached in quad.pipelines {
                    self.device.destroy_pipeline(cached.pipeline, None);
                    self.device.destroy_pipeline_layout(cached.layout, None);
                }
                if quad.vertex_buffer != vk::Buffer::null() {
                    self.unmap_host(quad.vertex_memory, quad.vertex_mapped);
                    self.device.destroy_buffer(quad.vertex_buffer, None);
                    self.free_allocation(quad.vertex_memory);
                }
                if quad.staging != vk::Buffer::null() {
                    self.unmap_host(quad.staging_memory, quad.staging_mapped);
                    self.device.destroy_buffer(quad.staging, None);
                    self.free_allocation(quad.staging_memory);
                }
                self.device.destroy_image_view(quad.texture_view, None);
                self.device.destroy_image(quad.texture, None);
                self.free_allocation(quad.texture_memory);
                self.device.destroy_descriptor_pool(quad.pool, None);
                self.device.destroy_sampler(quad.sampler, None);
                self.device
                    .destroy_descriptor_set_layout(quad.set_layout, None);
            }
        }
    }
}


/// Translate one quad shader whole under the SPIR-V
/// rules `shader` names: no coordinate adjustment,
/// loop bounding never forced, the 1.0 floor (the
/// quad spells no f16).
fn quad_spirv(wgsl: &str) -> Result<Vec<u32>, RecorderError> {
    let module =
        naga::front::wgsl::parse_str(wgsl).map_err(|why| RecorderError::Shader(why.to_string()))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|why| RecorderError::Shader(why.to_string()))?;
    let mut options = naga::back::spv::Options {
        lang_version: (1, 0),
        force_loop_bounding: false,
        ..Default::default()
    };
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    naga::back::spv::write_vec(&module, &info, &options, None)
        .map_err(|why| RecorderError::Shader(why.to_string()))
}
