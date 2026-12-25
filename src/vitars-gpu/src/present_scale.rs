//! The last step of a present: the console's 960x544 picture, scaled to the canvas's REAL
//! device pixels with each source pixel kept crisp.
//!
//! # Why the browser's own scaling is not good enough
//! The canvas used to be 960x544 and the browser stretched it to the screen with bilinear
//! filtering. On a phone that is a ~2x non-integer stretch, and every hard-edged pixel the
//! title draws - text above all - comes out soft: a baseball title's warning screen is a 1:1 texel-for-pixel
//! blit of hard-edged glyphs (measured: the rendered frame is crisp and matches the desktop
//! texel for texel), and the user saw it blurred on the phone while a golf title's antialiased font
//! survived the blur. Nearest-neighbour (`image-rendering: pixelated`) is crisp but at a
//! non-integer ratio it drops or doubles whole columns unevenly.
//!
//! # What this does
//! The frame renders into a 960x544 STAGE texture exactly as it rendered into the canvas before
//! (so every probe, shot and destination-colour read sees the same image), and one full-screen
//! pass samples it into the device-sized surface. The present filter Settings named decides
//! the sample: sharp bilinear (the default) keeps a source pixel's exact colour inside it and
//! blends across the seam between two source pixels over exactly ONE output pixel - the
//! area-correct answer for a pixel boundary that falls part-way through a screen pixel, as
//! sharp as the screen can show the console's pixels with no column dropped or doubled.
//! Bilinear is the plain linear resample, and nearest takes the nearest source texel whole.
//! Each filter draws through its own shader variant - the simple filters share one with
//! no FXAA or FSR body in it - built on first use, the same split the direct Vulkan
//! present quad makes, so both present paths answer the setting alike and neither
//! compiles a filter the setting never names.

pub struct Scaler {
    device: wgpu::Device,
    format: wgpu::TextureFormat,
    /// One pipeline per present-filter variant, built on
    /// first use: a filter Settings never names never
    /// compiles its shader.
    pipelines: std::cell::RefCell<[Option<wgpu::RenderPipeline>; 3]>,
    pipeline_layout: wgpu::PipelineLayout,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    stage: Option<Stage>,
}

pub struct Stage {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    bind: wgpu::BindGroup,
}

/// The present-filter helpers both present paths sample with,
/// spelled once and split by filter: a macro each because
/// `concat!` takes only literals, so each path splices exactly
/// the pieces its variant needs into its own shader. The simple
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
pub(crate) use {present_fsr_wgsl, present_fxaa_wgsl, present_tap_wgsl};

/// Which present shader a filter draws through: the simple
/// filters share one module with no heavy body in it, FXAA
/// and FSR each get their own. The index names the variant's
/// slot in each path's pipeline cache.
pub(crate) fn present_variant(filter: vitars_platform::knobs::PresentFilter) -> usize {
    use vitars_platform::knobs::PresentFilter;
    match filter {
        PresentFilter::SharpBilinear | PresentFilter::Bilinear | PresentFilter::Nearest => 0,
        PresentFilter::Fxaa => 1,
        PresentFilter::Fsr => 2,
    }
}

macro_rules! present_head_wgsl {
    () => {
        r#"
struct U { src: vec2<f32>, d: vec2<f32>, org: vec2<f32>, mode: vec2<f32>, inv: vec4<f32> };
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> u: U;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
"#
    };
}

/// The simple filters' shader: mode 1 is plain bilinear at
/// this pixel's own centre, mode 2 snaps to the centre of
/// the texel the centre falls in (the linear sampler then
/// returns that texel whole), and mode 0 is the
/// sharp-bilinear seam sample.
const SHADER_SIMPLE: &str = concat!(
    present_head_wgsl!(),
    r#"
@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  // This output pixel's centre, in source texel units (relative to the viewport's corner):
  // u.d is source texels per output pixel, per axis, and u.inv the seam scale's and the
  // source extent's inverses, all spelled by the uniform so no division runs a pixel.
  let t = (pos.xy - u.org) * u.d;
  // The nearest source-pixel seam; within half an output pixel of it the sample slides across
  // the seam linearly (one output pixel of blend), elsewhere it sits on a texel centre.
  var uv = t * u.inv.zw;
  if (u.mode.x > 1.5) {
    uv = (floor(t) + vec2<f32>(0.5)) * u.inv.zw;
  } else if (u.mode.x <= 0.5) {
    let seam = floor(t + 0.5);
    let off = clamp((t - seam) * u.inv.xy, vec2<f32>(-0.5), vec2<f32>(0.5));
    uv = (seam + off) * u.inv.zw;
  }
  return textureSampleLevel(tex, samp, uv, 0.0);
}
"#
);

/// The FXAA shader: the filter over the source texels at
/// this pixel's centre, and nothing else.
const SHADER_FXAA: &str = concat!(
    present_head_wgsl!(),
    present_tap_wgsl!(),
    present_fxaa_wgsl!(),
    r#"
@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let t = (pos.xy - u.org) * u.d;
  return present_fxaa(t, u.src, u.inv.zw);
}
"#
);

/// The FSR shader: reconstruction over the source texels at
/// this pixel's centre, and nothing else.
const SHADER_FSR: &str = concat!(
    present_head_wgsl!(),
    present_tap_wgsl!(),
    present_fsr_wgsl!(),
    r#"
@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let t = (pos.xy - u.org) * u.d;
  return present_fsr(t, u.src, u.inv.zw);
}
"#
);

/// The wgpu present shader for `filter`'s variant.
fn present_shader(filter: vitars_platform::knobs::PresentFilter) -> &'static str {
    [SHADER_SIMPLE, SHADER_FXAA, SHADER_FSR][present_variant(filter)]
}

impl Scaler {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Scaler {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present-scale"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("present-scale"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("present-scale"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present-scale"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Scaler {
            device: device.clone(),
            format,
            pipelines: std::cell::RefCell::new([None, None, None]),
            pipeline_layout,
            layout,
            sampler,
            uniform,
            stage: None,
        }
    }

    /// The pipeline for `filter`'s variant, built on first
    /// use and kept for the scaler's life.
    fn pipeline(&self, filter: vitars_platform::knobs::PresentFilter) -> wgpu::RenderPipeline {
        let slot = present_variant(filter);
        if let Some(pipeline) = &self.pipelines.borrow()[slot] {
            return pipeline.clone();
        }
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("present-scale"),
            source: wgpu::ShaderSource::Wgsl(present_shader(filter).into()),
        });
        let pipeline = self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("present-scale"),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: self.format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.borrow_mut()[slot] = Some(pipeline.clone());
        pipeline
    }

    /// The 960x544 stage the frame renders into, created on first use.
    pub fn stage(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat, w: u32, h: u32) {
        if self.stage.as_ref().is_none_or(|s| s.texture.width() != w || s.texture.height() != h) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("present-stage"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                // Everything the canvas texture was used for, plus being sampled by the scale.
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("present-scale"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: self.uniform.as_entire_binding() },
                ],
            });
            self.stage = Some(Stage { texture, view, bind });
        }
    }

    /// The stage, if one has been created.
    pub fn current(&self) -> Option<&Stage> {
        self.stage.as_ref()
    }

    /// Upload a tightly packed RGBA8 picture into the stage, for a frame the
    /// guest presented from memory instead of rendering through GXM. The
    /// stage must already be sized to the picture ([`Self::stage`]); the
    /// bytes are converted to the stage texture's format. False when there
    /// is no stage of that size, the byte count does not match, or the stage
    /// format has no conversion here - the caller clears rather than showing
    /// a guessed interpretation. Queued on `queue`, so it lands before the
    /// submit that scales the stage onto the surface.
    pub fn upload_rgba(&self, queue: &wgpu::Queue, width: u32, height: u32, rgba: &[u8]) -> bool {
        let Some(stage) = self.stage.as_ref() else {
            return false;
        };
        if stage.texture.width() != width
            || stage.texture.height() != height
            || rgba.len() != width as usize * height as usize * 4
        {
            return false;
        }
        let Some(bytes) = stage_bytes(stage.texture.format(), rgba) else {
            return false;
        };
        let bytes_per_row = (bytes.len() / height.max(1) as usize) as u32;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &stage.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        true
    }

    /// Scale the stage onto `dst` (the surface view, `dw`x`dh` device pixels).
    pub fn encode(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, dst: &wgpu::TextureView, dw: u32, dh: u32) {
        self.encode_rect(queue, encoder, dst, (0, 0, dw, dh));
    }

    /// Scale the stage into the `(x, y, w, h)` rectangle of `dst`, clearing the rest of it to
    /// black - the desktop window, whose surface is the whole window and whose picture is
    /// letterboxed inside it (the browser sizes its canvas to the picture instead).
    pub fn encode_rect(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dst: &wgpu::TextureView,
        rect: (u32, u32, u32, u32),
    ) {
        self.encode_rect_filtered(
            queue,
            encoder,
            dst,
            rect,
            vitars_platform::knobs::present_filter(),
        );
    }

    /// [`Self::encode_rect`] at a named present filter, so the pixel
    /// tests can prove each mode without touching the process-wide
    /// knob other tests read.
    fn encode_rect_filtered(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dst: &wgpu::TextureView,
        (x, y, dw, dh): (u32, u32, u32, u32),
        filter: vitars_platform::knobs::PresentFilter,
    ) {
        let Some(stage) = self.stage.as_ref() else { return };
        let (sw, sh) = (stage.texture.width() as f32, stage.texture.height() as f32);
        let u = uniform_bytes((sw, sh), (dw, dh), (x, y), filter);
        queue.write_buffer(&self.uniform, 0, &u);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("present-scale"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(x as f32, y as f32, dw.max(1) as f32, dh.max(1) as f32, 0.0, 1.0);
        pass.set_pipeline(&self.pipeline(filter));
        pass.set_bind_group(0, &stage.bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// The scaler uniform: source extent, source texels a
/// destination pixel, viewport origin, the present
/// filter's mode in its pair's first slot, and the seam
/// scale's and source extent's inverses, matching the
/// shader's `U`. The reciprocals spell here so the
/// fragment stage divides by none of them a pixel.
fn uniform_bytes(
    src: (f32, f32),
    dst: (u32, u32),
    org: (u32, u32),
    filter: vitars_platform::knobs::PresentFilter,
) -> [u8; 48] {
    let mut u = [0u8; 48];
    let d = (src.0 / dst.0.max(1) as f32, src.1 / dst.1.max(1) as f32);
    let values = [
        src.0,
        src.1,
        d.0,
        d.1,
        org.0 as f32,
        org.1 as f32,
        filter.mode(),
        0.0,
        1.0 / d.0.max(1e-6),
        1.0 / d.1.max(1e-6),
        1.0 / src.0.max(1.0),
        1.0 / src.1.max(1.0),
    ];
    for (i, v) in values.into_iter().enumerate() {
        u[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    u
}

/// RGBA8 bytes in `format`'s layout, or `None` for a format with no
/// conversion here. The stage takes the surface's render format, which on
/// the platforms this presents to is an 8-bit unorm pair or 10-bit packed.
fn stage_bytes(format: wgpu::TextureFormat, rgba: &[u8]) -> Option<std::borrow::Cow<'_, [u8]>> {
    use wgpu::TextureFormat as F;
    match format {
        F::Rgba8Unorm | F::Rgba8UnormSrgb => Some(std::borrow::Cow::Borrowed(rgba)),
        F::Bgra8Unorm | F::Bgra8UnormSrgb => {
            let mut out = rgba.to_vec();
            for px in out.chunks_exact_mut(4) {
                px.swap(0, 2);
            }
            Some(std::borrow::Cow::Owned(out))
        }
        F::Rgb10a2Unorm => {
            let mut out = Vec::with_capacity(rgba.len());
            for px in rgba.chunks_exact(4) {
                let widen = |v: u8| u32::from(v) << 2 | u32::from(v) >> 6;
                let word = widen(px[0])
                    | widen(px[1]) << 10
                    | widen(px[2]) << 20
                    | u32::from(px[3] >> 6) << 30;
                out.extend_from_slice(&word.to_le_bytes());
            }
            Some(std::borrow::Cow::Owned(out))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{present_shader, stage_bytes, uniform_bytes, Scaler};
    use vitars_platform::knobs::PresentFilter;
    use wgpu::TextureFormat as F;

    /// Each variant's shader carries only its own filter:
    /// the simple filters' module has no FXAA or FSR body
    /// for a runtime branch to keep reachable, and neither
    /// heavy filter carries the other.
    #[test]
    fn each_present_shader_carries_only_its_own_filter() {
        for filter in [
            PresentFilter::SharpBilinear,
            PresentFilter::Bilinear,
            PresentFilter::Nearest,
        ] {
            let wgsl = present_shader(filter);
            assert!(!wgsl.contains("present_fxaa"), "{filter:?} carries FXAA");
            assert!(!wgsl.contains("present_fsr"), "{filter:?} carries FSR");
        }
        let fxaa = present_shader(PresentFilter::Fxaa);
        assert!(fxaa.contains("present_fxaa"), "fxaa body present");
        assert!(!fxaa.contains("present_fsr"), "fxaa carries FSR");
        let fsr = present_shader(PresentFilter::Fsr);
        assert!(fsr.contains("present_fsr"), "fsr body present");
        assert!(!fsr.contains("present_fxaa"), "fsr carries FXAA");
        // The seam scale and source extent arrive inverted
        // in the uniform: no division a panel pixel, and
        // no division a filter tap.
        let simple = present_shader(PresentFilter::SharpBilinear);
        assert!(simple.contains("(t - seam) * u.inv.xy"), "pushed seam scale: {simple}");
        assert!(!fxaa.contains("q / src"), "fxaa tap division: {fxaa}");
        assert!(!fsr.contains("q / src"), "fsr tap division: {fsr}");
    }

    #[test]
    fn the_uniform_carries_the_present_filter_mode() {
        for (filter, mode) in [
            (PresentFilter::SharpBilinear, 0.0f32),
            (PresentFilter::Bilinear, 1.0),
            (PresentFilter::Nearest, 2.0),
            (PresentFilter::Fxaa, 3.0),
            (PresentFilter::Fsr, 4.0),
        ] {
            let u = uniform_bytes((960.0, 544.0), (1920, 1088), (0, 0), filter);
            let slot = |i: usize| f32::from_le_bytes(u[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!([slot(0), slot(1)], [960.0, 544.0], "{filter:?} source");
            assert_eq!([slot(2), slot(3)], [0.5, 0.5], "{filter:?} texels a pixel");
            assert_eq!(slot(6), mode, "{filter:?} mode slot");
            assert_eq!(slot(7), 0.0, "{filter:?} spare slot stays clear");
            assert_eq!([slot(8), slot(9)], [2.0, 2.0], "{filter:?} inverse seam scale");
            assert_eq!(
                [slot(10), slot(11)],
                [1.0 / 960.0, 1.0 / 544.0],
                "{filter:?} inverse source extent"
            );
        }
    }

    /// Each present filter on a real device (lavapipe on the work
    /// host): a 2x1 black/white stage scaled to 7 output pixels.
    /// Nearest is pure texels with the step at the seam pixel,
    /// sharp bilinear blends only that one seam pixel, and plain
    /// bilinear spreads the blend over several. Hosts with no wgpu
    /// adapter skip.
    #[test]
    fn each_present_filter_scales_the_stage_its_own_way() {
        let instance = wgpu::Instance::default();
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()
        else {
            eprintln!("no GPU adapter - skipping the present filter scale test");
            return;
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("present-filter-test"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            },
        )) else {
            eprintln!("no GPU device - skipping the present filter scale test");
            return;
        };
        let mut scaler = Scaler::new(&device, F::Rgba8Unorm);
        scaler.stage(&device, F::Rgba8Unorm, 2, 1);
        assert!(scaler.upload_rgba(&queue, 2, 1, &[0, 0, 0, 255, 255, 255, 255, 255]));
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("present-filter-target"),
            size: wgpu::Extent3d { width: 7, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: F::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        // Texture-to-buffer rows are 256-byte aligned.
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present-filter-readback"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scale = |filter: PresentFilter| -> Vec<u8> {
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            scaler.encode_rect_filtered(&queue, &mut encoder, &view, (0, 0, 7, 1), filter);
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &target,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(1),
                    },
                },
                wgpu::Extent3d { width: 7, height: 1, depth_or_array_layers: 1 },
            );
            queue.submit([encoder.finish()]);
            readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let values: Vec<u8> = readback
                .slice(..)
                .get_mapped_range()
                .expect("mapped readback")
                .chunks_exact(4)
                .take(7)
                .map(|texel| {
                    assert_eq!(
                        [texel[1], texel[2], texel[3]],
                        [texel[0], texel[0], 255],
                        "grey opaque texel"
                    );
                    texel[0]
                })
                .collect();
            readback.unmap();
            values
        };
        assert_eq!(
            scale(PresentFilter::Nearest),
            [0, 0, 0, 255, 255, 255, 255],
            "nearest: pure texels, the step at the seam pixel"
        );
        let sharp = scale(PresentFilter::SharpBilinear);
        assert_eq!(&sharp[..3], [0, 0, 0], "sharp interior black: {sharp:?}");
        assert_eq!(&sharp[4..], [255, 255, 255], "sharp interior white: {sharp:?}");
        assert!(
            (120..=136).contains(&sharp[3]),
            "sharp blends only the seam pixel, near half: {sharp:?}"
        );
        let bilinear = scale(PresentFilter::Bilinear);
        let blended = bilinear
            .iter()
            .filter(|value| **value != 0 && **value != 255)
            .count();
        assert!(
            blended >= 3,
            "bilinear spreads the blend over several pixels: {bilinear:?}"
        );
        assert!(
            bilinear.windows(2).all(|pair| pair[0] <= pair[1]),
            "one black-to-white transition: {bilinear:?}"
        );
        // FXAA blends the step instead of stepping, and FSR's
        // transition is no wider than bilinear's with its seam
        // neighbours closer to the extremes. The diagonal and
        // flat proofs live on the direct Vulkan present quad,
        // which shares the shader algorithm.
        let fxaa = scale(PresentFilter::Fxaa);
        assert!(
            fxaa.iter().any(|value| *value != 0 && *value != 255),
            "fxaa blends the step: {fxaa:?}"
        );
        assert!(
            fxaa.windows(2).all(|pair| pair[0] <= pair[1]),
            "fxaa one transition: {fxaa:?}"
        );
        let fsr = scale(PresentFilter::Fsr);
        let fsr_blended = fsr
            .iter()
            .filter(|value| **value != 0 && **value != 255)
            .count();
        assert!(
            fsr_blended <= blended,
            "fsr transition no wider than bilinear: fsr {fsr:?} bilinear {bilinear:?}"
        );
        assert!(
            fsr[2] <= bilinear[2] && fsr[4] >= bilinear[4],
            "fsr seam neighbours closer to the extremes: fsr {fsr:?} bilinear {bilinear:?}"
        );
        assert!(
            fsr.windows(2).all(|pair| pair[0] <= pair[1]),
            "fsr one transition: {fsr:?}"
        );
    }

    #[test]
    fn stage_bytes_converts_rgba_to_the_stage_format() {
        let rgba = [10, 20, 30, 255, 200, 100, 50, 255];
        assert_eq!(
            stage_bytes(F::Rgba8Unorm, &rgba).as_deref(),
            Some(&rgba[..])
        );
        assert_eq!(
            stage_bytes(F::Bgra8Unorm, &rgba).as_deref(),
            Some(&[30, 20, 10, 255, 50, 100, 200, 255][..])
        );
        // 255 widens to 1023, alpha 255 to 3: white at full alpha is all ones.
        assert_eq!(
            stage_bytes(F::Rgb10a2Unorm, &[255, 255, 255, 255]).as_deref(),
            Some(&[0xff, 0xff, 0xff, 0xff][..])
        );
        assert_eq!(
            stage_bytes(F::Rgb10a2Unorm, &[0, 0, 0, 255]).as_deref(),
            Some(&[0, 0, 0, 0xc0][..])
        );
        assert!(stage_bytes(F::Rgba16Float, &rgba).is_none());
    }
}
