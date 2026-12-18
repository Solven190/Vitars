use super::*;
use vitars_platform::gpu::{
    DrawSpace, GpuRawExpand, GxmMaterial, GxpAttr, GxpTex, RegionClip, RttTarget, SourceCodec,
    SrcLevel, Texels,
};
use vitars_shader::gxpwrite::{
    self, ContainerSpec, InterpolantSpec, ParamSpec, ProgramSpec, VertexOutputs,
};
use vitars_shader::ir::Bank;
use vitars_shader::usse::asm::{self, Dest, Src};

/// Record a retained surface from CPU bytes alone, as the
/// bookkeeping tests spell it: no GPU image is held.
fn record_cpu(retained: &mut RetainedTargets, key: RetainedKey, rgba: Arc<[u8]>) {
    let bytes = rgba.len();
    retained.record(key, None, Some(rgba), bytes, &mut |_| {});
}

/// Substitution over live surfaces carrying CPU bytes, as
/// the shape tests spell it: nothing materialises.
fn substitute_cpu<'a>(
    scene: &'a RenderScene,
    rendered: &[GxmChainTarget],
    live: &[bool],
    retained: &mut RetainedTargets,
) -> Result<std::borrow::Cow<'a, RenderScene>, IneligibleReason> {
    let mut slots: Vec<LiveColour> = rendered
        .iter()
        .zip(live)
        .map(|(target, live)| {
            let mut slot = LiveColour::new(TargetSurface {
                addr: target.data_addr,
                width: target.width,
                height: target.height,
                stride_px: target.stride_px,
                format: target.format,
                gamma: target.gamma,
            });
            slot.standing = *live;
            slot.cpu = Some(target.rgba.clone());
            slot
        })
        .collect();
    match substitute_rendered(scene, &mut slots, retained, &|_| {
        Err(VulkanError::InvalidDraw("no materialisation in shape tests"))
    }) {
        Ok((scene, _)) => Ok(scene),
        Err(PlanError::Ineligible(reason)) => Err(reason),
        Err(PlanError::Vulkan(error)) => panic!("materialisation refused: {error}"),
    }
}

/// A retained GPU image with null handles: bookkeeping
/// tests count its destruction, never call Vulkan on it.
fn null_colour(width: u32, height: u32) -> ColourImage {
    ColourImage {
        image: vk::Image::null(),
        memory: vk::DeviceMemory::null(),
        view: vk::ImageView::null(),
        width,
        height,
        kind: ColourKind::Unorm8,
        sampleable: true,
        initialized: true,
    }
}

#[test]
fn chain_readbacks_name_only_final_and_small_writebacks() {
    let at = |addr: u32, width: u32, height: u32| {
        let mut pass = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        let target = pass.target.as_mut().expect("target");
        target.data_addr = addr;
        target.width = width;
        target.height = height;
        target.stride_px = width;
        pass
    };
    // No cap: the final picture alone crosses.
    let chain = [at(0x1000, 8, 4), at(0x2000, 8, 4), at(0x3000, 8, 4)];
    assert_eq!(chain_readbacks(&chain, 0), [false, false, true]);
    // A cap covering each target names every latest surface.
    assert_eq!(chain_readbacks(&chain, 32), [true, true, true]);
    // A superseded surface at one address does not read
    // back behind its replacement; the replacement does.
    let chain = [at(0x1000, 8, 4), at(0x1000, 8, 4), at(0x3000, 8, 4)];
    assert_eq!(chain_readbacks(&chain, 32), [false, true, true]);
    // A large target painting only a small clipped region
    // is a region writeback candidate; painting it whole
    // is not.
    let mut strip = draw([0.0, 1.0, 0.0, 1.0]);
    strip.region_clip = RegionClip {
        mode: RegionClip::OUTSIDE,
        rect: [0, 0, 7, 3],
    };
    let mut large = scene(vec![strip]);
    {
        let target = large.target.as_mut().expect("target");
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
    }
    let chain = [large, at(0x3000, 8, 4)];
    assert_eq!(chain_readbacks(&chain, 32), [true, true]);
    let mut whole = at(0x1000, 720, 408);
    whole.draws[0].gxp.as_mut().expect("gxp").viewport = [360.0, 360.0, 204.0, -204.0, 0.5, 0.5];
    let chain = [whole, at(0x3000, 8, 4)];
    assert_eq!(chain_readbacks(&chain, 32), [false, true]);
}

#[test]
fn chain_retains_name_standing_and_later_read_surfaces() {
    let mut final_pass = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    final_pass.target.as_mut().expect("target").data_addr = 0x3000;
    // A depth store over its own colour supersedes the
    // surface: unread behind it, no image is retained.
    let mut stored = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    stored.depth_addr = 0x1000;
    stored.zls_control = 0x4;
    assert_eq!(
        chain_retains(&[stored.clone(), final_pass.clone()]),
        [false, true]
    );
    // A later pass sampling the superseded surface reads
    // it, so its image is retained for the sample.
    let mut reader_draw = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut reader_draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.guest_bytes_unwritten = true;
    }
    let mut reader = scene(vec![reader_draw]);
    reader.target.as_mut().expect("target").data_addr = 0x3000;
    assert_eq!(chain_retains(&[stored, reader]), [true, true]);
    // Standing surfaces retain whether or not a later pass
    // reads them: the next frame composes onto them.
    let first = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    assert_eq!(chain_retains(&[first, final_pass]), [true, true]);
}

#[test]
fn direct_sample_is_exact_or_cpu() {
    let surface = TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 4,
        stride_px: 8,
        format: 0,
        gamma: false,
    };
    let mut draw = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x1000;
    tex.width = 8;
    tex.height = 4;
    tex.base_format = 0x0c;
    tex.row_bytes = 32;
    tex.guest_bytes_unwritten = true;
    assert!(direct_sample(tex, &surface));
    // Each inexactness keeps the CPU reconstruction: gamma,
    // pitch, a mip chain, a selector swizzle, a window.
    tex.gamma = true;
    assert!(!direct_sample(tex, &surface));
    tex.gamma = false;
    tex.row_bytes = 64;
    assert!(!direct_sample(tex, &surface));
    tex.row_bytes = 32;
    tex.levels = 2;
    assert!(!direct_sample(tex, &surface));
    tex.levels = 1;
    tex.swizzle = 0x1000;
    assert!(!direct_sample(tex, &surface));
    tex.swizzle = 0;
    tex.width = 4;
    assert!(!direct_sample(tex, &surface));
}

#[test]
fn exact_sample_binds_the_gpu_image_and_inexact_materialises_once() {
    let reader = |width: u32, row_bytes: u32| {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = width;
        tex.height = 4;
        tex.base_format = 0x0c;
        tex.row_bytes = row_bytes;
        tex.rgba = Texels::ready(vec![0; (width * 4 * 4) as usize]);
        tex.guest_bytes_unwritten = true;
        let mut reader = scene(vec![bound]);
        reader.target.as_mut().expect("target").data_addr = 0x3000;
        reader
    };
    let slot = || {
        let mut slot = LiveColour::new(TargetSurface {
            addr: 0x1000,
            width: 8,
            height: 4,
            stride_px: 8,
            format: 0,
            gamma: false,
        });
        slot.standing = true;
        slot.gpu = Some(null_colour(8, 4).reference(0));
        slot
    };
    // Exact: the retained image binds directly, the scene
    // is borrowed whole, and nothing crosses to the CPU.
    let exact = reader(8, 32);
    let (scene_out, direct) = substitute_rendered(
        &exact,
        &mut [slot()],
        &mut RetainedTargets::new(),
        &|_| panic!("exact sample must not materialise"),
    )
    .expect("exact sample");
    assert!(matches!(scene_out, std::borrow::Cow::Borrowed(_)));
    assert_eq!(direct.len(), 1);
    assert_eq!((direct[0].0, direct[0].1, direct[0].2), (0, false, 0));
    // Inexact window: bytes materialise once and cache on
    // the live surface, so a second reader reuses them.
    let window = reader(4, 16);
    let mut live = [slot()];
    let calls = std::cell::Cell::new(0);
    let materialize = |_: ColourRef| {
        calls.set(calls.get() + 1);
        Ok::<Arc<[u8]>, VulkanError>([255, 0, 0, 255].repeat(32).into())
    };
    for _ in 0..2 {
        let (scene_out, direct) =
            substitute_rendered(&window, &mut live, &mut RetainedTargets::new(), &materialize)
                .expect("window sample");
        assert!(direct.is_empty());
        let tex = &scene_out.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
        assert!(tex.rgba.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    }
    assert_eq!(calls.get(), 1);
}

#[test]
fn retained_gpu_images_recycle_through_every_retirement() {
    let mut destroyed = 0;
    let mut retained = RetainedTargets::new();
    let key = (0x1000, 2, 1, 2, 0, false);
    retained.record(key, Some(null_colour(2, 1)), None, 8, &mut |_| {
        destroyed += 1;
    });
    // The held image seeds composition on the GPU.
    assert!(matches!(
        retained.start(key, [0.0; 4], false),
        ColourStart::LoadGpu(_)
    ));
    // Re-recording retires the replaced image exactly once.
    retained.record(key, Some(null_colour(2, 1)), None, 8, &mut |_| {
        destroyed += 1;
    });
    assert_eq!(destroyed, 1);
    // Invalidation retires what it drops.
    retained.invalidate(
        &RttTarget {
            data_addr: 0x1000,
            width: 2,
            height: 1,
            format: 0,
            gamma: false,
            msaa_downscale: false,
            multisample: 0,
            stride_px: 2,
        },
        &mut |_| destroyed += 1,
    );
    assert_eq!(destroyed, 2);
    assert_eq!(retained.bytes, 0);
    // An untouched image ages out through the same path.
    retained.record(key, Some(null_colour(2, 1)), None, 8, &mut |_| {
        destroyed += 1;
    });
    for _ in 0..=RETAINED_TTL_FRAMES {
        retained.begin_frame(&mut |_| destroyed += 1);
    }
    assert_eq!(destroyed, 3);
    // The alpha-not-stored kind seeds from materialised
    // bytes, never the GPU image whose alpha lane differs.
    let f11 = (0x2000, 2, 1, 2, 0x2100_0000, false);
    retained.record(
        f11,
        Some(null_colour(2, 1)),
        Some([0; 16].into()),
        16,
        &mut |_| destroyed += 1,
    );
    assert!(matches!(
        retained.start(f11, [0.0; 4], false),
        ColourStart::LoadCpu(_)
    ));
    retained.discard(&mut |_| destroyed += 1);
    assert_eq!(destroyed, 4);
}

#[test]
fn pipeline_key_equality_is_exact() {
    let key = |vprog: Arc<[u8]>, samples: u32| PipelineKey {
        vprog,
        fprog: Arc::from([2u8; 8]),
        patched: Arc::from([]),
        colour_masked_off: false,
        vertex_layout: vec![(0, 0, 1, 4, [0; 4])],
        sampler_units: vec![0],
        vertex_sampler_units: Vec::new(),
        mem_windows: [None, None],
        vsa_lanes: 4,
        fsa_lanes: 4,
        blend_state: [0; 7],
        fragment_program_enabled: true,
        depth_write: true,
        depth_func: 0,
        depth_bias: (0, 0),
        cull_mode: 0,
        stencil: [0; 14],
        two_sided: false,
        depth_format: vk::Format::D32_SFLOAT_S8_UINT,
        colour: ColourKind::Unorm8,
        alpha_single: false,
        needs_dest: false,
        dest_blend: None,
        primitive: 0,
        samples,
    };
    let shared: Arc<[u8]> = Arc::from([1u8; 64]);
    // Same shared blob, same state: equal. Equal content in
    // another allocation: still equal. A scalar difference
    // or different content: not equal.
    assert!(key(shared.clone(), 1) == key(shared, 1));
    assert!(key(Arc::from([1u8; 64]), 1) == key(Arc::from([1u8; 64]), 1));
    assert!(key(Arc::from([1u8; 64]), 1) != key(Arc::from([1u8; 64]), 2));
    assert!(key(Arc::from([1u8; 64]), 1) != key(Arc::from([9u8; 64]), 1));
}

/// Independent passes queue back to back and a composing
/// pass seeds from the retained GPU image: intermediate
/// targets read nothing back, and the final picture is
/// exactly the composition.
#[test]
fn independent_chain_passes_pipeline_and_compose() {
    let device = match Device::open() {
        Ok(device) => device,
        Err(VulkanError::LoaderUnavailable(why)) => {
            eprintln!("no usable Vulkan on this host - skipping: {why}");
            return;
        }
        Err(VulkanError::NoGraphicsDevice) => {
            eprintln!("Vulkan present but no graphics device - skipping");
            return;
        }
        Err(other) => panic!("Vulkan device open failed: {other}"),
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut green = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    green.target.as_mut().expect("target").data_addr = 0x2000;
    // Composes onto the first target from its retained
    // GPU image, queued behind the writer.
    let mut blue_draw = draw([0.0, 0.0, 1.0, 1.0]);
    blue_draw.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 3, 3],
    };
    let blue = scene(vec![blue_draw]);
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[red, green, blue], clear, 0)
            .expect("pipelined chain"),
    );
    assert_eq!(targets.len(), 3);
    // No writeback cap was named, so only the final
    // picture crossed to the CPU.
    assert!(targets[0].rgba.is_empty());
    assert!(targets[1].rgba.is_empty());
    assert_eq!(targets[2].rgba.len(), 8 * 4 * 4);
    assert!(
        targets[2]
            .rgba
            .chunks_exact(4)
            .any(|t| t == [255, 0, 0, 255])
    );
    assert!(
        targets[2]
            .rgba
            .chunks_exact(4)
            .any(|t| t == [0, 0, 255, 255])
    );
}

#[test]
fn viewport_past_the_target_is_exact() {
    // A viewport extending past the target draws: Vulkan
    // clips it by scissor, so the guest rectangle stands
    // instead of refusing the scene whole.
    let mut gxp = draw([1.0, 0.0, 0.0, 1.0]).gxp.expect("gxp");
    gxp.viewport = [2.0, 4.0, 2.0, -4.0, 0.5, 0.5];
    assert_eq!(
        planned_viewport(&gxp, 8, 4),
        Some((-2.0, -2.0, 8.0, 8.0))
    );
    gxp.viewport = [4.0, 0.0, 2.0, -2.0, 0.5, 0.5];
    assert_eq!(planned_viewport(&gxp, 8, 4), None);
}

#[test]
fn cube_and_float_texture_shapes_are_exact() {
    let limits = vk::PhysicalDeviceLimits {
        max_image_dimension2_d: 4096,
        max_image_dimension_cube: 4096,
        max_image_array_layers: 256,
        ..Default::default()
    };
    let mut tex = textured_draw(2, 0.0, 1.0)
        .gxp
        .expect("gxp")
        .textures[0]
        .tex
        .clone();
    // A cube: six square RGBA8 faces stacked in the source,
    // one level whatever chain the guest declared.
    tex.width = 4;
    tex.height = 4;
    tex.faces = 6;
    tex.levels = 3;
    tex.rgba = Texels::ready(vec![0; 4 * 4 * 4 * 6]);
    let shape = texture_shape(&tex, true, &limits).expect("cube shape");
    assert_eq!(shape.format, vk::Format::R8G8B8A8_UNORM);
    assert_eq!((shape.layers, shape.cube, shape.levels), (6, true, 1));
    assert_eq!(shape.expected_bytes, 4 * 4 * 4 * 6);
    // The same texture on a 2D sampler binds face 0; a
    // non-square cube and another face count refuse. A flat
    // square texture on a cube sampler replicates into six
    // faces, as on the wgpu path: the source carries one
    // face, the image six.
    let shape = texture_shape(&tex, false, &limits).expect("cube face 0 shape");
    assert_eq!((shape.layers, shape.faces, shape.cube), (1, 6, false));
    let mut flat = tex.clone();
    flat.faces = 1;
    flat.rgba = Texels::ready(vec![0; 4 * 4 * 4]);
    let shape = texture_shape(&flat, true, &limits).expect("flat cube shape");
    assert_eq!((shape.layers, shape.faces, shape.cube), (6, 1, true));
    assert_eq!(shape.expected_bytes, 4 * 4 * 4);
    let mut oblong = tex.clone();
    oblong.height = 2;
    assert!(texture_shape(&oblong, true, &limits).is_none());
    let mut three = tex.clone();
    three.faces = 3;
    assert!(texture_shape(&three, true, &limits).is_none());
    // The float seams upload at eight bytes a texel, one
    // level, in their exact Vulkan formats.
    for (seam, format) in [
        (TexelSeam::Rgba16Float, vk::Format::R16G16B16A16_SFLOAT),
        (TexelSeam::Rg32Float, vk::Format::R32G32_SFLOAT),
    ] {
        let mut float = flat.clone();
        float.width = 2;
        float.height = 1;
        float.levels = 1;
        float.texel = seam;
        float.rgba = Texels::ready(vec![0; 2 * 8]);
        let shape = texture_shape(&float, false, &limits).expect("float shape");
        assert_eq!(shape.format, format);
        assert_eq!((shape.layers, shape.cube, shape.levels), (1, false, 1));
        assert_eq!(shape.bytes_per_texel, 8);
        assert_eq!(shape.expected_bytes, 16);
    }
    // Gamma still selects the sRGB spelling for RGBA8 alone.
    let mut gamma = flat.clone();
    gamma.gamma = true;
    assert_eq!(
        texture_shape(&gamma, false, &limits).expect("gamma").format,
        vk::Format::R8G8B8A8_SRGB
    );
    // Linear filtering is required only where it can happen:
    // a mip-linear sampler clamped to one level filters
    // nothing between levels.
    let mut mip_linear = flat.clone();
    mip_linear.mip_filter = 1;
    assert!(!texture_filter_linear(&mip_linear, 1));
    assert!(texture_filter_linear(&mip_linear, 2));
    mip_linear.mag_filter_linear = true;
    assert!(texture_filter_linear(&mip_linear, 1));
    // Format features: sampled and transfer-destination
    // always, linear filtering only when asked.
    let plain = vk::FormatFeatureFlags::SAMPLED_IMAGE
        | vk::FormatFeatureFlags::TRANSFER_DST;
    assert!(texture_format_usable(plain, false));
    assert!(!texture_format_usable(plain, true));
    assert!(texture_format_usable(
        plain | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
        true
    ));
    assert!(!texture_format_usable(
        vk::FormatFeatureFlags::SAMPLED_IMAGE,
        false
    ));
    // Image properties must carry the whole shape: a cube
    // past the format's layer cap refuses at planning.
    let properties = vk::ImageFormatProperties {
        max_extent: vk::Extent3D {
            width: 4096,
            height: 4096,
            depth: 1,
        },
        max_mip_levels: 1,
        max_array_layers: 6,
        ..Default::default()
    };
    assert!(texture_format_fits(&properties, &tex, &shape));
    let capped = vk::ImageFormatProperties {
        max_array_layers: 1,
        ..properties
    };
    assert!(!texture_format_fits(&capped, &tex, &shape));
}

/// The real loader, where the host has one: a cube map
/// samples the face its direction names, and the float
/// seams sample their exact texels. Hosts without Vulkan
/// skip; a device that cannot sample a float format
/// skips that seam alone.
#[test]
fn the_host_draws_cube_and_float_textures() {
    let device = match Device::open() {
        Ok(device) => device,
        Err(VulkanError::LoaderUnavailable(why)) => {
            eprintln!("no usable Vulkan on this host - skipping: {why}");
            return;
        }
        Err(VulkanError::NoGraphicsDevice) => {
            eprintln!("Vulkan present but no graphics device - skipping");
            return;
        }
        Err(other) => panic!("Vulkan device open failed: {other}"),
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    for (direction, face) in [
        ([1.0, 0.0, 0.0], [255, 0, 0, 255]),
        ([-1.0, 0.0, 0.0], [0, 255, 0, 255]),
        ([0.0, 0.0, -1.0], [255, 0, 255, 255]),
    ] {
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![cube_draw(direction)]), clear)
                .expect("cube scene"),
        );
        assert!(
            pixels.chunks_exact(4).all(|t| t == face),
            "direction {direction:?} sampled another face"
        );
    }
    // A flat texture on the cube sampler refuses whole.
    let mut flat = cube_draw([1.0, 0.0, 0.0]);
    Arc::make_mut(&mut flat.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .faces = 1;
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![flat]), clear)
            .expect("flat on cube"),
        GxmSceneOutcome::Ineligible(IneligibleReason::Texture)
    );
    // Both float seams: left texel red, right green, at
    // eight bytes a texel.
    let half = |value: u16| value.to_le_bytes();
    let seams: [(TexelSeam, Vec<u8>); 2] = [
        (
            TexelSeam::Rgba16Float,
            [
                half(0x3c00),
                half(0),
                half(0),
                half(0x3c00),
                half(0),
                half(0x3c00),
                half(0),
                half(0x3c00),
            ]
            .concat(),
        ),
        (
            TexelSeam::Rg32Float,
            [1.0f32, 0.0, 0.0, 1.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ),
    ];
    for (seam, bytes) in seams {
        let mut draw = textured_draw(2, 0.25, 0.75);
        let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.texel = seam;
        tex.row_bytes = 16;
        tex.rgba = Texels::ready(bytes);
        match renderer.draw_scene(&device, &scene(vec![draw]), clear) {
            Ok(GxmSceneOutcome::Drawn(pixels)) => {
                assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255], "{seam:?}");
                assert_eq!(texel(&pixels, 7, 0), [0, 255, 0, 255], "{seam:?}");
            }
            Ok(GxmSceneOutcome::Ineligible(IneligibleReason::Texture)) => {
                eprintln!("device cannot sample {seam:?} - skipping that seam");
            }
            other => panic!("float scene failed: {other:?}"),
        }
    }
}

/// The authored window/sampler pairs link to the bindings the
/// Vulkan layouts spell: window at group 0/1 binding 1, vertex
/// samplers in group 2 after the fragment pairs, and the
/// module compiles to SPIR-V whole. This runs where the host
/// draw below cannot.
#[test]
fn authored_window_and_sampler_pairs_link_to_their_bindings() {
    let linked = vitars_shader::link_programs_memo(
        &mem_vertex_program(),
        &mem_fragment_program(),
        vitars_shader::LinkOptions {
            dual_source: false,
            raw_units: 0,
            raw64_output: false,
            dest_multisampled: false,
            guest_attrs: Vec::new(),
            colour_output_masked_off: false,
            alpha_to_red: false,
            patched_against: None,
        },
    )
    .expect("window pair links");
    assert_eq!(linked.vertex_bindings.mem_windows.len(), 1);
    assert_eq!(linked.vertex_bindings.mem_windows[0].bytes, 64);
    assert_eq!(linked.fragment_bindings.mem_windows.len(), 1);
    assert!(linked.wgsl.contains("@group(0) @binding(1)"));
    assert!(linked.wgsl.contains("@group(1) @binding(1)"));
    let wgsl = inject_clip_fixup(&linked.wgsl, ZFix::Viewport, true, false, None, true, true)
        .expect("clip fixup");
    wgsl_to_spirv(&vitars_shader::wgsl::hoist_diagnostics(&wgsl)).expect("window module compiles");
    let linked = vitars_shader::link_programs_memo(
        &sampler_vertex_program(),
        &texture_fragment(),
        vitars_shader::LinkOptions {
            dual_source: false,
            raw_units: 0,
            raw64_output: false,
            dest_multisampled: false,
            guest_attrs: Vec::new(),
            colour_output_masked_off: false,
            alpha_to_red: false,
            patched_against: None,
        },
    )
    .expect("sampler pair links");
    assert_eq!(linked.fragment_bindings.samplers.len(), 1);
    assert_eq!(linked.vertex_bindings.samplers.len(), 1);
    assert_eq!(linked.vertex_bindings.samplers[0].unit, 0);
    for binding in 0..4 {
        assert!(
            linked
                .wgsl
                .contains(&format!("@group(2) @binding({binding})")),
            "group 2 binding {binding} declared"
        );
    }
    let wgsl = inject_clip_fixup(&linked.wgsl, ZFix::Viewport, true, false, None, true, true)
        .expect("clip fixup");
    wgsl_to_spirv(&vitars_shader::wgsl::hoist_diagnostics(&wgsl)).expect("sampler module compiles");
}

/// An authored destination-reading pair links to the
/// destination texture at group 3 binding 1 and compiles to
/// SPIR-V whole; the host draw below is the device proof.
#[test]
fn authored_destination_pair_links_to_its_binding() {
    let linked = vitars_shader::link_programs_memo(
        &vertex_program(),
        &dest_fragment(),
        vitars_shader::LinkOptions {
            dual_source: false,
            raw_units: 0,
            raw64_output: false,
            dest_multisampled: false,
            guest_attrs: Vec::new(),
            colour_output_masked_off: false,
            alpha_to_red: false,
            patched_against: None,
        },
    )
    .expect("destination pair links");
    assert!(linked.reads_dest_color);
    assert!(!linked.dual_source);
    assert!(linked.dest_blend.is_none());
    assert!(linked.wgsl.contains("@group(3) @binding(1)"));
    let wgsl = inject_clip_fixup(&linked.wgsl, ZFix::Viewport, true, false, None, true, true)
        .expect("clip fixup");
    wgsl_to_spirv(&vitars_shader::wgsl::hoist_diagnostics(&wgsl))
        .expect("destination module compiles");
}

/// A destination-reading draw composites over the attachment
/// as the earlier draw left it: red, then destination plus
/// green, is yellow. Before the copy existed the whole scene
/// refused by name. Hosts without Vulkan skip.
#[test]
fn the_host_draws_destination_reads() {
    let device = match Device::open() {
        Ok(device) => device,
        Err(VulkanError::LoaderUnavailable(why)) => {
            eprintln!("no usable Vulkan on this host - skipping: {why}");
            return;
        }
        Err(VulkanError::NoGraphicsDevice) => {
            eprintln!("Vulkan present but no graphics device - skipping");
            return;
        }
        Err(other) => panic!("Vulkan device open failed: {other}"),
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = draw([1.0, 0.0, 0.0, 1.0]);
    let mut over = draw([0.0, 1.0, 0.0, 0.0]);
    over.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![red, over]), clear)
            .expect("destination scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 255, 0, 255]));
}

/// Guest-memory windows and vertex samplers draw on the real
/// loader: a vertex window, a fragment window, a vertex
/// sampler, and an unbound fragment unit's zero texel. Each
/// refused whole before - memory window and vertex sampler by
/// name - so a drawn readback is the pass-after proof. Hosts
/// without Vulkan skip.
#[test]
fn the_host_draws_memory_windows_and_vertex_samplers() {
    let device = match Device::open() {
        Ok(device) => device,
        Err(VulkanError::LoaderUnavailable(why)) => {
            eprintln!("no usable Vulkan on this host - skipping: {why}");
            return;
        }
        Err(VulkanError::NoGraphicsDevice) => {
            eprintln!("Vulkan present but no graphics device - skipping");
            return;
        }
        Err(other) => panic!("Vulkan device open failed: {other}"),
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let window = |colour: [f32; 4]| {
        let mut bytes = vec![0u8; 64];
        for (i, value) in colour.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        vec![(0x8000u32, Arc::from(bytes.as_slice()))]
    };
    // Vertex window: green from guest memory, not the attribute.
    let mut vertex_window = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = vertex_window.gxp.as_mut().expect("gxp");
        gxp.vprog = mem_vertex_program().into();
        gxp.mem_windows = window([0.0, 1.0, 0.0, 1.0]);
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![vertex_window]), clear)
            .expect("vertex window scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 255, 0, 255]));
    // Fragment window: blue from its own table.
    let mut fragment_window = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = fragment_window.gxp.as_mut().expect("gxp");
        gxp.fprog = mem_fragment_program().into();
        gxp.frag_mem_windows = window([0.0, 0.0, 1.0, 1.0]);
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![fragment_window]), clear)
            .expect("fragment window scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));
    // A capture that carried no window bytes refuses whole
    // rather than feeding the loads zeroes.
    let mut missing = draw([1.0, 0.0, 0.0, 1.0]);
    missing.gxp.as_mut().expect("gxp").vprog = mem_vertex_program().into();
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![missing]), clear)
            .expect("missing window scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::MemoryWindow)
    );
    // Vertex sampler: the colour attribute's xy names the
    // green texel of the two-texel texture.
    let mut vertex_sampler = textured_draw(2, 0.75, 0.75);
    {
        let gxp = vertex_sampler.gxp.as_mut().expect("gxp");
        gxp.vprog = sampler_vertex_program().into();
        gxp.fprog = colour_fragment().into();
        gxp.vertex_textures = gxp.textures.clone();
        gxp.textures = Arc::from([]);
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![vertex_sampler]), clear)
            .expect("vertex sampler scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 255, 0, 255]));
    // An unbound fragment unit - the unreadable descriptor the
    // builder left empty - binds the zero texel and draws.
    let mut unbound = textured_draw(2, 0.25, 0.75);
    unbound.gxp.as_mut().expect("gxp").textures = Arc::from([]);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![unbound]), clear)
            .expect("unbound unit scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 0, 0]));
}

#[test]
fn eligibility_predicates_are_exact() {
    let kind = |format, gamma| {
        ColourKind::of(&RttTarget {
            data_addr: 0x1000,
            width: 8,
            height: 4,
            format,
            gamma,
            msaa_downscale: false,
            multisample: 0,
            stride_px: 8,
        })
    };
    assert_eq!(kind(0, false), ColourKind::Unorm8);
    assert_eq!(kind(0, true), ColourKind::Srgb8);
    assert_eq!(kind(0x4100_0000, false), ColourKind::Float16);
    assert_eq!(kind(0x1100_0000, false), ColourKind::Raw64);
    assert_eq!(kind(0x0100_0000, false), ColourKind::Raw64);
    // The readback is the attachment's own bytes: eight a
    // texel for the float and raw64 kinds, four for the
    // byte kinds. Sizing it at four for every kind truncated
    // the logged 720x408 half-float target's readback to
    // half its surface, and its exact sample then refused
    // on length alone.
    assert_eq!(kind(0, false).readback_size(720, 408), 1_175_040);
    assert_eq!(kind(0, true).readback_size(720, 408), 1_175_040);
    assert_eq!(kind(0x4100_0000, false).readback_size(720, 408), 2_350_080);
    assert_eq!(kind(0x0100_0000, false).readback_size(720, 408), 2_350_080);
    assert_eq!(kind(0x1100_0000, false).readback_size(720, 408), 2_350_080);
    assert_eq!(effective_lod_min(15, 1), 0);
    assert_eq!(effective_lod_min(2, 4), 2);
    assert_eq!(effective_lod_min(15, 4), 3);
}

/// Memory-window packing is the wgpu chain's layout exactly:
/// headers, placements, storage past a uniform binding,
/// per-draw union sharing, and the raw-target fill that keeps
/// row padding. A count disagreement or an over-range block
/// packs nothing, so planning refuses whole.
#[test]
fn memory_window_blocks_pack_exactly() {
    use vitars_shader::module::MemWindow;
    let spec = |bytes, per_draw| MemWindow {
        buffer_index: 0,
        bytes,
        base_sa: 20,
        base_offset: 0,
        per_draw,
    };
    let captured = vec![
        (0x8000u32, Arc::from([1u8; 64].as_slice())),
        (0x9000, Arc::from([2u8; 32].as_slice())),
    ];
    let block = pack_windows(&[spec(64, false), spec(32, false)], &captured, None, 65536)
        .expect("fixed block");
    assert!(!block.storage);
    assert_eq!(block.bytes.len(), 32 + 64 + 32);
    assert_eq!(&block.bytes[0..4], &0x8000u32.to_le_bytes());
    assert_eq!(&block.bytes[16..20], &0x9000u32.to_le_bytes());
    assert!(block.bytes[32..96].iter().all(|b| *b == 1));
    assert!(block.bytes[96..128].iter().all(|b| *b == 2));
    // Count disagreement and an over-range block pack nothing.
    assert!(pack_windows(&[spec(64, false)], &captured, None, 65536).is_none());
    assert!(pack_windows(&[spec(64, false)], &captured[..1], None, 32).is_none());
    // Past 64 KiB the linked module declares storage.
    let big = vec![(0x8000u32, Arc::from(vec![7u8; 70000].as_slice()))];
    let block = pack_windows(&[spec(70000, false)], &big, None, 1 << 20).expect("storage");
    assert!(block.storage);
    // Per-draw: overlapping windows share one union copy, and
    // each header names its words and first word.
    let overlapping = vec![
        (0x1000u32, Arc::from([3u8; 64].as_slice())),
        (0x1010, Arc::from([4u8; 64].as_slice())),
    ];
    let block = pack_windows(
        &[spec(1 << 20, true), spec(1 << 20, true)],
        &overlapping,
        Some(&[64, 64]),
        1 << 20,
    )
    .expect("per-draw block");
    assert!(block.storage);
    assert_eq!(block.bytes.len(), 32 + 80);
    let header = |i: usize| {
        let at = i * 16;
        [
            u32::from_le_bytes(block.bytes[at..at + 4].try_into().expect("base")),
            u32::from_le_bytes(block.bytes[at + 4..at + 8].try_into().expect("words")),
            u32::from_le_bytes(block.bytes[at + 8..at + 12].try_into().expect("first")),
        ]
    };
    assert_eq!(header(0), [0x1000, 16, 8]);
    assert_eq!(header(1), [0x1010, 16, 12]);
    // The second window's bytes win where they overlap the
    // first's, as one snapshot of the same memory.
    assert!(block.bytes[32..48].iter().all(|b| *b == 3));
    assert!(block.bytes[48..112].iter().all(|b| *b == 4));
    // Raw fill: texel rows land, pitch padding keeps its bytes.
    let mut window = (0x2000u32, Arc::from([9u8; 64].as_slice()));
    let readback: Vec<u8> = (0..32).collect();
    assert!(fill_window_from_raw(
        &mut window,
        0x2000,
        2,
        2,
        4,
        &readback
    ));
    assert_eq!(&window.1[0..16], &readback[0..16]);
    assert!(window.1[16..32].iter().all(|b| *b == 9));
    assert_eq!(&window.1[32..48], &readback[16..32]);
    assert!(window.1[48..64].iter().all(|b| *b == 9));
    assert!(!fill_window_from_raw(
        &mut window,
        0x8000,
        2,
        2,
        4,
        &readback
    ));
}

/// A block texture's guest range is its blocks, not its decoded
/// seam: pricing PVRTC/BC per texel row claimed four to eight
/// times the bytes and refused by false overlap with a nearby
/// surface. Border modes spell as the wgpu chain spells them,
/// and the float seam never demands linear filtering.
#[test]
fn block_texture_guest_ranges_are_exact() {
    let mut tex = textured_draw(2, 0.0, 1.0).gxp.expect("gxp").textures[0]
        .tex
        .clone();
    // PVRTC 4bpp 512x512: 128x128 blocks of 8 bytes.
    tex.base_format = 0x83;
    tex.width = 512;
    tex.height = 512;
    tex.row_bytes = 1024;
    tex.levels = 1;
    assert_eq!(texture_guest_bytes(&tex), 128 * 128 * 8);
    // Its chain adds each level's blocks, not a seam estimate.
    tex.levels = 3;
    assert_eq!(
        texture_guest_bytes(&tex),
        (128 * 128 + 64 * 64 + 32 * 32) * 8
    );
    // BC3 256x256: 64x64 blocks of 16 bytes.
    tex.base_format = 0x87;
    tex.width = 256;
    tex.height = 256;
    tex.row_bytes = 1024;
    tex.levels = 1;
    assert_eq!(texture_guest_bytes(&tex), 64 * 64 * 16);
    // A strided RGBA8 window keeps its wider pitch.
    tex.base_format = 0x0c;
    tex.width = 64;
    tex.height = 32;
    tex.row_bytes = 512;
    assert_eq!(texture_guest_bytes(&tex), 512 * 32);
    // The measured G-buffer neighbours: a 720x408 depth
    // plane at stride 736 and the 720x408 half-float target
    // beside it. Both pitches sit under the Morton-padded
    // stride (1024 texels), so both are linear and priced
    // at their rows; Morton pricing claimed the next
    // allocation and refused the chain whole.
    tex.base_format = 0x15;
    tex.width = 720;
    tex.height = 408;
    tex.row_bytes = 2944;
    assert_eq!(texture_guest_bytes(&tex), 2944 * 408);
    tex.base_format = 0x1b;
    tex.row_bytes = 5760;
    assert_eq!(texture_guest_bytes(&tex), 5760 * 408);
    // A pitch at the padded stride can spell the swizzled
    // layout, so it keeps the Morton price.
    tex.base_format = 0x15;
    tex.row_bytes = 4096;
    assert_eq!(texture_guest_bytes(&tex), 1024 * 512 * 4);
    for (mode, want) in [
        (4, vk::SamplerAddressMode::REPEAT),
        (5, vk::SamplerAddressMode::CLAMP_TO_EDGE),
        (6, vk::SamplerAddressMode::CLAMP_TO_EDGE),
        (7, vk::SamplerAddressMode::CLAMP_TO_EDGE),
    ] {
        assert_eq!(address_mode(mode), Some(want), "mode {mode}");
    }
    assert_eq!(address_mode(8), None);
    tex.texel = TexelSeam::Rg32Float;
    tex.min_filter_linear = true;
    tex.mag_filter_linear = true;
    assert!(!texture_filter_linear(&tex, 1));
}

/// A guest multisampled target rasterises at its exact
/// count and resolves: a diagonal edge blends where the
/// single-sample pass steps, a composition pass seeds its
/// samples from the retained image so uncovered texels keep
/// it, and the shapes this path cannot carry exact -
/// raw-sample storage, an unknown mode, a depth hand-off -
/// refuse by name. Hosts without Vulkan, or without the
/// count, skip the drawing half.
#[test]
fn multisampled_targets_resolve_and_seed_on_vulkan() {
    assert_eq!(target_sample_count(0, false, false), Some(1));
    assert_eq!(target_sample_count(0, true, false), Some(1));
    assert_eq!(target_sample_count(1, true, false), Some(2));
    assert_eq!(target_sample_count(2, true, false), Some(4));
    assert_eq!(target_sample_count(1, false, false), None);
    assert_eq!(target_sample_count(2, false, false), None);
    assert_eq!(target_sample_count(3, true, false), None);
    assert_eq!(target_sample_count(2, false, true), Some(1));
    // The retained image is the resolved one either way, so
    // its identity does not split on the sample state.
    let plain = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut sampled = plain.clone();
    {
        let target = sampled.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    assert_eq!(
        retained_key(plain.target.as_ref().expect("target")),
        retained_key(sampled.target.as_ref().expect("target"))
    );
    assert_eq!(chain_shape(&[plain, sampled]), Ok(()));

    let device = match Device::open() {
        Ok(device) => device,
        Err(VulkanError::LoaderUnavailable(why)) => {
            eprintln!("no usable Vulkan on this host - skipping: {why}");
            return;
        }
        Err(VulkanError::NoGraphicsDevice) => {
            eprintln!("Vulkan present but no graphics device - skipping");
            return;
        }
        Err(other) => panic!("Vulkan device open failed: {other}"),
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // The shapes with no exact spelling refuse whole.
    let mut raw = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    raw.target.as_mut().expect("target").multisample = 2;
    assert_eq!(
        renderer.draw_scene(&device, &raw, clear).expect("raw scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa)
    );
    let mut unknown = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    {
        let target = unknown.target.as_mut().expect("target");
        target.multisample = 3;
        target.msaa_downscale = true;
    }
    assert_eq!(
        renderer
            .draw_scene(&device, &unknown, clear)
            .expect("unknown mode scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa)
    );
    let mut stored = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    {
        let target = stored.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    stored.depth_addr = 0x4000;
    stored.zls_control = 0x4;
    assert_eq!(
        renderer
            .draw_scene(&device, &stored, clear)
            .expect("msaa depth store scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa)
    );

    // A diagonal half-plane: its edge crosses texels, so a
    // resolved pass blends them and a single-sample pass
    // cannot.
    let diagonal = |colour: [f32; 4]| {
        let mut draw = draw(colour);
        draw.gxp.as_mut().expect("gxp").vertices = vertices_at(
            [
                [-1.0, -1.0, 0.0, 1.0],
                [1.0, -1.0, 0.0, 1.0],
                [-1.0, 1.0, 0.0, 1.0],
            ],
            colour,
        )
        .into();
        draw
    };
    let mut msaa = scene(vec![diagonal([1.0, 0.0, 0.0, 1.0])]);
    {
        let target = msaa.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    let pixels = match renderer
        .draw_scene(&device, &msaa, clear)
        .expect("msaa scene")
    {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa) => {
            eprintln!("device cannot attach 4x - skipping");
            return;
        }
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("msaa scene refused: {}", reason.as_str())
        }
    };
    assert!(
        pixels
            .chunks_exact(4)
            .any(|t| t[0] > 0 && t[0] < 255 && t[1] == 0 && t[3] == 255),
        "a resolved edge texel blends: {pixels:?}"
    );
    assert!(pixels.chunks_exact(4).any(|t| t == [255, 0, 0, 255]));
    assert!(pixels.chunks_exact(4).any(|t| t == [0, 0, 0, 255]));
    // The same pair at one sample is another pipeline: the
    // cache key names the count.
    let single = scene(vec![diagonal([1.0, 0.0, 0.0, 1.0])]);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &single, clear)
            .expect("single scene"),
    );
    assert!(
        pixels
            .chunks_exact(4)
            .all(|t| t == [255, 0, 0, 255] || t == [0, 0, 0, 255]),
        "a single-sample edge steps: {pixels:?}"
    );
    assert_eq!(renderer.cached_pipelines(), 2);

    // Composition: a red multisampled pass, then a green
    // diagonal into the same target. The second pass seeds
    // its samples from the retained red, so uncovered
    // texels stay red and the edge blends red into green.
    let mut red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut green = scene(vec![diagonal([0.0, 1.0, 0.0, 1.0])]);
    for scene in [&mut red, &mut green] {
        let target = scene.target.as_mut().expect("target");
        target.multisample = 1;
        target.msaa_downscale = true;
    }
    // Vulkan guarantees 4x framebuffer counts, not 2x, so a
    // device without 2x skips only this half.
    match renderer
        .draw_chain(&device, &[red, green], clear, 0)
        .expect("msaa composition chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            let pixels = &targets[1].rgba;
            assert!(pixels.chunks_exact(4).any(|t| t == [255, 0, 0, 255]));
            assert!(pixels.chunks_exact(4).any(|t| t == [0, 255, 0, 255]));
            assert!(
                pixels
                    .chunks_exact(4)
                    .any(|t| t[0] > 0 && t[0] < 255 && t[1] > 0 && t[1] < 255),
                "a seeded edge texel blends red into green: {pixels:?}"
            );
        }
        GxmChainOutcome::Ineligible(IneligibleReason::TargetMsaa) => {
            eprintln!("device cannot attach 2x - skipping composition half");
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("msaa composition refused: {}", reason.as_str())
        }
    }

}

/// A small FORCE_STORE depth-stencil surface is read back
/// in guest plane form for the caller to write into guest
/// memory; over the cap it stays on the GPU alone.
#[test]
fn stored_depth_stencil_reads_back_for_guest_memory() {
    let device = match Device::open() {
        Ok(device) => device,
        Err(VulkanError::LoaderUnavailable(why)) => {
            eprintln!("no usable Vulkan on this host - skipping: {why}");
            return;
        }
        Err(VulkanError::NoGraphicsDevice) => {
            eprintln!("Vulkan present but no graphics device - skipping");
            return;
        }
        Err(other) => panic!("Vulkan device open failed: {other}"),
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // A near strip over the left half, marking stencil 255
    // there; the rest keeps the cleared depth and stencil.
    let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
    strip.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 3, 3],
    };
    {
        let gxp = strip.gxp.as_mut().expect("gxp");
        gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 0xff, 0, 2, 0, 0, 0xff, 0xff, 0xff];
    }
    let mut writer = scene(vec![strip]);
    writer.depth_addr = 0x4000;
    writer.stencil_addr = 0x5000;
    // DF32_S8, linear, stride 32, FORCE_STORE.
    writer.zls_control = 0x0006_6000 | 0x4;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[writer.clone()], clear, 65536)
            .expect("depth writeback chain"),
    );
    let writeback = targets[0]
        .depth_writeback
        .as_ref()
        .expect("stored surface reads back");
    assert_eq!(
        (
            writeback.depth_addr,
            writeback.stencil_addr,
            writeback.width,
            writeback.height,
            writeback.stride_samples,
            writeback.depth_sample_bytes
        ),
        (0x4000, 0x5000, 8, 4, 32, 4)
    );
    let depth_at = |x: usize, y: usize| {
        let at = (y * 8 + x) * 4;
        f32::from_le_bytes(writeback.depth[at..at + 4].try_into().expect("depth texel"))
    };
    assert!(depth_at(0, 0) < 0.5, "strip depth {}", depth_at(0, 0));
    assert_eq!(depth_at(7, 0), 1.0, "cleared depth beside the strip");
    assert_eq!(writeback.stencil[0], 255);
    assert_eq!(writeback.stencil[7], 0);
    // Over the cap nothing is read back.
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[writer], clear, 31)
            .expect("capped depth chain"),
    );
    assert_eq!(targets[0].depth_writeback, None);
}

#[test]
fn retained_targets_load_across_frames() {
    let mut retained = RetainedTargets::new();
    let key = (0x1000, 2, 1, 2, 0, false);
    // A new image clears; the drawn pass is then kept whole.
    assert!(matches!(
        retained.start(key, [1.0, 0.0, 0.0, 1.0], false),
        ColourStart::Clear([1.0, 0.0, 0.0, 1.0])
    ));
    record_cpu(&mut retained, key, [255, 0, 0, 255, 0, 255, 0, 255].into());
    // The next frame's first pass loads it, so a spinner-only
    // frame keeps the card earlier frames drew.
    retained.begin_frame(&mut |_| {});
    match retained.start(key, [0.0; 4], false) {
        ColourStart::LoadCpu(rgba) => {
            assert_eq!(&*rgba, [255, 0, 0, 255, 0, 255, 0, 255]);
        }
         _ => panic!("retained image must load"),
    }
    // The clear-every-frame A/B knob restores clearing, and a
    // different extent or pitch at the same address is a new
    // image, not a reinterpretation of the retained one.
    assert!(matches!(
        retained.start(key, [0.0; 4], true),
        ColourStart::Clear(_)
    ));
    assert!(matches!(
        retained.start((0x1000, 2, 2, 2, 0, false), [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    assert!(matches!(
        retained.start((0x1000, 2, 1, 4, 0, false), [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    // Recording an overlapping surface keeps the older image
    // for a descriptor still naming its view: both overlay in
    // record order, while a load under the older identity
    // clears rather than resurrecting overwritten rows.
    // Invalidating a named target drops what a refused
    // frame's other writer replaced.
    record_cpu(&mut retained, (0x1000, 2, 2, 2, 0, false), [0; 16].into());
    assert!(matches!(
        retained.start(key, [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    let held = retained.sample_overlay_keys(0x1000, 16);
    assert_eq!(held.len(), 2);
    assert_eq!(held[0], key);
    assert_eq!(held[1], (0x1000, 2, 2, 2, 0, false));
    retained.invalidate(&RttTarget {
        data_addr: 0x1000,
        width: 2,
        height: 2,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 2,
    }, &mut |_| {});
    assert_eq!(retained.bytes, 0);
    // Re-recording replaces without double-counting bytes, and
    // past the cap the store clears wholesale rather than
    // growing without bound.
    record_cpu(&mut retained, key, [0; 8].into());
    record_cpu(&mut retained, key, [0; 8].into());
    assert_eq!(retained.bytes, 8);
    let big = vec![0u8; RETAINED_CAP];
    record_cpu(&mut retained, (0x2000, 4096, 4096, 4096, 0, false), big.into());
    assert_eq!(retained.bytes, RETAINED_CAP);
    assert!(matches!(
        retained.start(key, [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    // An image larger than the cap is never kept.
    record_cpu(
        &mut retained,
        (0x3000, 8192, 4096, 8192, 0, false),
        vec![0u8; RETAINED_CAP + 4].into(),
    );
    assert!(matches!(
        retained.start((0x3000, 8192, 4096, 8192, 0, false), [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    // An image nothing touches past the reclaim horizon ages
    // out instead of resurrecting at a recycled address.
    record_cpu(&mut retained, key, [0; 8].into());
    for _ in 0..=RETAINED_TTL_FRAMES {
        retained.begin_frame(&mut |_| {});
    }
    assert!(matches!(
        retained.start(key, [0.0; 4], false),
        ColourStart::Clear(_)
    ));
}

#[test]
fn depth_writeback_plan_and_encode_are_exact() {
    let mut scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    scene.depth_addr = 0x8000;
    scene.stencil_addr = 0x9000;
    // DF32_S8, linear, stride 32 samples, FORCE_STORE.
    scene.zls_control = 0x0006_6000 | 0x4;
    let plan = depth_writeback_plan(&scene, true, 65536).expect("df32_s8 plan");
    assert_eq!(
        (plan.width, plan.height, plan.stride_samples),
        (8, 4, 32)
    );
    assert!(plan.write_depth && plan.write_stencil);
    // The cap, the store bit, tiled layout and an unknown
    // format each hold the writeback back whole.
    assert_eq!(depth_writeback_plan(&scene, true, 31), None);
    assert_eq!(depth_writeback_plan(&scene, true, 0), None);
    assert_eq!(depth_writeback_plan(&scene, false, 65536), None);
    let mut no_store = scene.clone();
    no_store.zls_control &= !0x4;
    assert_eq!(depth_writeback_plan(&no_store, true, 65536), None);
    let mut tiled = scene.clone();
    tiled.zls_control |= 0x0001_0000;
    assert_eq!(depth_writeback_plan(&tiled, true, 65536), None);
    let mut unknown = scene.clone();
    unknown.zls_control = 0x4;
    assert_eq!(depth_writeback_plan(&unknown, true, 65536), None);
    // Every published format plans in its own form.
    for (format, depth, stencil) in [
        (0x0004_4000, true, false),
        (0x0002_2000, false, true),
        (0x0006_6000, true, true),
        (0x000C_C000, true, false),
        (0x000E_E000, true, true),
        (0x0126_6000, true, true),
        (0x0244_4000, true, false),
    ] {
        let mut shaped = scene.clone();
        shaped.zls_control = format | 0x4;
        let plan = depth_writeback_plan(&shaped, true, 65536).expect("format plan");
        assert_eq!((plan.write_depth, plan.write_stencil), (depth, stencil));
    }
    // Encode: float copies whole, unorm widens, packed and
    // D16 quantise, a short copy writes nothing.
    let half = 0.5f32.to_le_bytes();
    assert_eq!(
        encode_guest_depth(0x0004_4000, vk::Format::D32_SFLOAT, &half, &[], 1),
        Some(half.to_vec())
    );
    assert_eq!(
        encode_guest_depth(
            0x0126_6000,
            vk::Format::D24_UNORM_S8_UINT,
            &0x00ff_ffffu32.to_le_bytes(),
            &[0x5a],
            1
        ),
        Some(0x5aff_ffffu32.to_le_bytes().to_vec())
    );
    assert_eq!(
        encode_guest_depth(0x0244_4000, vk::Format::D32_SFLOAT, &half, &[], 1),
        Some(32768u16.to_le_bytes().to_vec())
    );
    assert_eq!(
        encode_guest_depth(0x0004_4000, vk::Format::D32_SFLOAT, &half[..2], &[], 1),
        None
    );
    // A later store whose strided rows reach the earlier
    // plane supersedes it even when its tight extent only
    // touches, and a later depth plane over the earlier
    // stencil plane supersedes across planes.
    let plan = depth_writeback_plan(&scene, true, 65536).expect("plan");
    let mut later = scene.clone();
    later.depth_addr = 0x8000 - 0x800;
    later.stencil_addr = 0;
    // Stride 256 samples: rows write through 0x8000.
    later.zls_control = 0x0004_4000 | 0x4 | (7 << 3);
    assert!(depth_writeback_superseded(&[later], true, &plan));
    let mut cross = scene.clone();
    cross.depth_addr = 0x9000;
    cross.stencil_addr = 0;
    cross.zls_control = 0x0004_4000 | 0x4;
    assert!(depth_writeback_superseded(&[cross], true, &plan));
    let mut clear = scene.clone();
    clear.depth_addr = 0x2_0000;
    clear.stencil_addr = 0x3_0000;
    assert!(!depth_writeback_superseded(&[clear], true, &plan));
}

#[test]
fn depth_intent_mirrors_the_wgpu_hand_off() {
    let format = vk::Format::D32_SFLOAT_S8_UINT;
    let mut scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    scene.depth_addr = 0x8000;
    // Neither bit: depth clears and nothing is kept.
    assert_eq!(
        depth_intent(&scene, 8, 4, format, true),
        DepthIntent {
            load: None,
            store: None
        }
    );
    // Load and store name the scene's own surface.
    scene.zls_control = 0x2 | 0x4;
    let key = depth_key(0x8000, 8, 4, format);
    assert_eq!(
        depth_intent(&scene, 8, 4, format, true),
        DepthIntent {
            load: Some(key),
            store: Some(key)
        }
    );
    // A split load surface loads from its own address and
    // still stores to the scene's.
    scene.depth_load_addr = 0x9000;
    assert_eq!(
        depth_intent(&scene, 8, 4, format, true),
        DepthIntent {
            load: Some(depth_key(0x9000, 8, 4, format)),
            store: Some(key),
        }
    );
    // No depth surface named: both bits are no-ops, the load
    // address included, exactly as the wgpu gates spell it.
    scene.depth_addr = 0;
    assert_eq!(
        depth_intent(&scene, 8, 4, format, true),
        DepthIntent {
            load: None,
            store: None
        }
    );
    // The A/B knob off is the wgpu arm back: clear, keep
    // nothing.
    scene.depth_addr = 0x8000;
    assert_eq!(
        depth_intent(&scene, 8, 4, format, false),
        DepthIntent {
            load: None,
            store: None
        }
    );
    // An empty scene produces no pass on the wgpu chain, so
    // neither bit acts; a scene whose draws all skip still
    // begins and ends its pass there and loads and stores
    // as named. `chain_shape` refuses both in a chain, so
    // this distinction is `draw_scene`'s contract alone.
    let mut empty = scene.clone();
    empty.draws.clear();
    empty.depth_addr = 0x8000;
    empty.depth_load_addr = 0;
    empty.zls_control = 0x2 | 0x4;
    assert_eq!(
        depth_intent(&empty, 8, 4, format, true),
        DepthIntent {
            load: None,
            store: None
        }
    );
    assert_eq!(depth_store_range(&empty, true), None);
    let mut skipped = scene.clone();
    skipped.draws[0].gxp.as_mut().expect("gxp").index_count = 0;
    skipped.depth_addr = 0x8000;
    skipped.depth_load_addr = 0;
    skipped.zls_control = 0x2 | 0x4;
    assert!(!scene_draws_anything(&skipped, 8, 4));
    assert_eq!(
        depth_intent(&skipped, 8, 4, format, true),
        DepthIntent {
            load: Some(key),
            store: Some(key)
        }
    );
    assert_eq!(depth_store_range(&skipped, true), Some((0x8000, 8 * 4 * 4)));
    // Extent and format are part of the identity: another
    // extent or format at the address is another surface.
    assert_ne!(depth_key(0x8000, 8, 8, format), key);
    assert_ne!(depth_key(0x8000, 8, 4, vk::Format::D24_UNORM_S8_UINT), key);
    assert_eq!(depth_bytes(8, 4), 8 * 4 * 8);
}

#[test]
fn retained_depth_store_bookkeeping_is_exact() {
    let format = vk::Format::D32_SFLOAT_S8_UINT;
    let key = depth_key(0x1000, 8, 4, format);
    let mut destroyed: Vec<u32> = Vec::new();
    let mut pending: DepthStore<u32> = DepthStore::new();
    // Staging replaces the same surface, destroying the image
    // it supersedes, without double-counting bytes.
    pending.stage(key, 0, 1, 256, &mut |p| destroyed.push(p));
    pending.stage(key, 0, 2, 256, &mut |p| destroyed.push(p));
    assert_eq!(destroyed, [1]);
    assert_eq!(pending.bytes, 256);
    assert_eq!(pending.peek(&key), Some(&2));
    // Staging an overlapping surface invalidates the older
    // one; an adjacent surface is untouched.
    let overlap = depth_key(0x1040, 8, 4, format);
    pending.stage(overlap, 0, 3, 256, &mut |p| destroyed.push(p));
    assert_eq!(destroyed, [1, 2]);
    assert_eq!(pending.peek(&key), None);
    let adjacent = depth_key(0x10c0, 8, 4, format);
    pending.stage(adjacent, 0, 4, 256, &mut |p| destroyed.push(p));
    assert_eq!(pending.peek(&overlap), Some(&3));
    assert_eq!(pending.bytes, 512);
    // Discarding pending destroys everything staged and
    // leaves nothing to commit.
    pending.discard(&mut |p| destroyed.push(p));
    destroyed.sort_unstable();
    assert_eq!(destroyed, [1, 2, 3, 4]);
    assert_eq!(pending.bytes, 0);
    assert!(pending.entries.is_empty());

    // Commit moves staged surfaces into the retained store.
    let mut retained: DepthStore<u32> = DepthStore::new();
    pending.stage(key, 0, 5, 256, &mut |p| destroyed.push(p));
    for (staged_key, entry) in pending.drain() {
        retained.record(
            staged_key,
            entry.stencil_addr,
            entry.payload,
            entry.bytes,
            &mut |p| destroyed.push(p),
        );
    }
    assert_eq!(retained.peek(&key), Some(&5));
    assert_eq!(pending.bytes, 0);
    // Invalidating a named range drops what overlaps it and
    // keeps the adjacent surface.
    retained.record(adjacent, 0, 6, 256, &mut |p| destroyed.push(p));
    retained.invalidate_range(0x1000, 128, &mut |p| destroyed.push(p));
    assert_eq!(retained.peek(&key), None);
    assert_eq!(retained.peek(&adjacent), Some(&6));
    assert_eq!(destroyed.last(), Some(&5));
    // An untouched surface ages out past the reclaim horizon.
    for _ in 0..=RETAINED_TTL_FRAMES {
        retained.begin_frame(&mut |p| destroyed.push(p));
    }
    assert_eq!(retained.peek(&adjacent), None);
    assert_eq!(retained.bytes, 0);
    // Past the cap the store clears wholesale at record time,
    // and a surface larger than the cap is never kept.
    retained.record(key, 0, 7, DEPTH_RETAINED_CAP, &mut |p| destroyed.push(p));
    retained.record(adjacent, 0, 8, 256, &mut |p| destroyed.push(p));
    assert_eq!(retained.peek(&key), None);
    assert_eq!(retained.peek(&adjacent), Some(&8));
    assert_eq!(retained.bytes, 256);
    retained.record(key, 0, 9, DEPTH_RETAINED_CAP + 8, &mut |p| {
        destroyed.push(p)
    });
    assert_eq!(retained.peek(&key), None);
    assert_eq!(destroyed.last(), Some(&9));
    // The oversize record still invalidated what it
    // overwrote: the adjacent surface stands, the same-key
    // surface does not resurrect.
    retained.record(adjacent, 0, 10, 256, &mut |p| destroyed.push(p));
    retained.record(adjacent, 0, 11, DEPTH_RETAINED_CAP + 8, &mut |p| {
        destroyed.push(p)
    });
    assert_eq!(retained.peek(&adjacent), None);
    assert!(destroyed.contains(&10) && destroyed.contains(&11));
    // A commit drains in staging order, a restaged surface
    // taking its latest pass's place, never hash order.
    let mut pending: DepthStore<u32> = DepthStore::new();
    for (addr, payload) in [(0x2000, 20), (0x3000, 30), (0x4000, 40), (0x2000, 21)] {
        pending.stage(depth_key(addr, 8, 4, format), 0, payload, 256, &mut |p| {
            destroyed.push(p)
        });
    }
    let drained: Vec<u32> = pending
        .drain()
        .into_iter()
        .map(|(_, entry)| entry.payload)
        .collect();
    assert_eq!(drained, [30, 40, 21]);
}

#[test]
fn cross_surface_invalidation_is_exact() {
    let format = vk::Format::D32_SFLOAT_S8_UINT;
    let key_a = depth_key(0x1000, 8, 4, format);
    let key_b = depth_key(0x1040, 8, 4, format);
    let mut destroyed: Vec<u32> = Vec::new();
    let mut pending: DepthStore<u32> = DepthStore::new();
    let mut committed: DepthStore<u32> = DepthStore::new();
    let mut sampled: DepthStore<u32> = DepthStore::new();
    let mut retained = RetainedTargets::new();
    // A staged store overlapping a committed surface retires
    // it at stage time: a later load of the committed key in
    // the same chain starts cleared, never resurrecting the
    // shadow the store overwrote.
    committed.record(key_a, 0, 10, 256, &mut |p| destroyed.push(p));
    stage_depth(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        key_b,
        0,
        11,
        256,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(depth_load(&pending, &committed, &key_a), None);
    assert_eq!(depth_load(&pending, &committed, &key_b), Some(&11));
    assert_eq!(destroyed, [10]);
    // Staging the committed key itself shadows it without
    // destroying it, and a later overlapping store then
    // retires both: the committed surface does not resurrect
    // behind the staged one it was shadowed by.
    pending.discard(&mut |p| destroyed.push(p));
    committed.record(key_a, 0, 12, 256, &mut |p| destroyed.push(p));
    stage_depth(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        key_a,
        0,
        13,
        256,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(depth_load(&pending, &committed, &key_a), Some(&13));
    assert_eq!(committed.peek(&key_a), Some(&12));
    stage_depth(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        key_b,
        0,
        14,
        256,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(depth_load(&pending, &committed, &key_a), None);
    assert_eq!(depth_load(&pending, &committed, &key_b), Some(&14));
    assert!(destroyed.contains(&12) && destroyed.contains(&13));
    pending.discard(&mut |p| destroyed.push(p));

    // A depth store retires retained colour it overlaps at
    // stage time and leaves an adjacent image standing.
    let colour = (0x2000, 8, 4, 8, 0, false);
    let adjacent_colour = (0x20c0, 8, 4, 8, 0, false);
    record_cpu(&mut retained, colour, [255, 0, 0, 255].repeat(32).into());
    record_cpu(&mut retained, adjacent_colour, [0, 255, 0, 255].repeat(32).into());
    stage_depth(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        depth_key(0x2040, 8, 4, format),
        0,
        15,
        256,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert!(matches!(
        retained.start(colour, [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    assert!(matches!(
        retained.start(adjacent_colour, [0.0; 4], false),
        ColourStart::LoadCpu(_)
    ));
    // Colour recorded at commit from a pass the store
    // followed is retired by the depth commit behind it,
    // while the adjacent image and the depth both stand.
    record_cpu(&mut retained, colour, [255, 0, 0, 255].repeat(32).into());
    commit_depth(
        &mut pending,
        &mut committed,
        &mut retained,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert!(matches!(
        retained.start(colour, [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    assert!(matches!(
        retained.start(adjacent_colour, [0.0; 4], false),
        ColourStart::LoadCpu(_)
    ));
    assert_eq!(
        committed.peek(&depth_key(0x2040, 8, 4, format)),
        Some(&15)
    );

    // A colour write retires pending and committed depth
    // and retained colour it overlaps, sparing only the
    // same pass's staged store.
    record_cpu(&mut retained, (0x3000, 8, 4, 8, 0, false), [255, 0, 0, 255].repeat(32).into());
    record_cpu(&mut retained, (0x3080, 8, 4, 8, 0, false), [0, 255, 0, 255].repeat(32).into());
    let key_c = depth_key(0x3000, 2, 4, format);
    let key_d = depth_key(0x3040, 8, 4, format);
    committed.record(key_c, 0, 16, 256, &mut |p| destroyed.push(p));
    pending.stage(key_d, 0, 17, 256, &mut |p| destroyed.push(p));
    colour_written(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        0x3000,
        128,
        Some(key_d),
        None,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(depth_load(&pending, &committed, &key_c), None);
    assert_eq!(depth_load(&pending, &committed, &key_d), Some(&17));
    assert!(matches!(
        retained.start((0x3000, 8, 4, 8, 0, false), [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    assert!(matches!(
        retained.start((0x3080, 8, 4, 8, 0, false), [0.0; 4], false),
        ColourStart::LoadCpu(_)
    ));
    colour_written(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        0x3000,
        128,
        None,
        None,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(depth_load(&pending, &committed, &key_d), None);

    // Recording colour at commit retires committed depth it
    // overlaps and leaves an adjacent surface standing; a
    // pending store staged after the colour pass is the
    // later write and survives the record.
    committed.record(key_c, 0, 18, 256, &mut |p| destroyed.push(p));
    let adjacent_depth = depth_key(0x3080, 8, 4, format);
    committed.record(adjacent_depth, 0, 19, 256, &mut |p| destroyed.push(p));
    stage_depth(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        depth_key(0x4000, 8, 4, format),
        0,
        20,
        256,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    record_colour(
        &mut retained,
        &mut committed,
        (0x3000, 8, 4, 8, 0, false),
        None,
        Some([255, 0, 0, 255].repeat(32).into()),
        128,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(committed.peek(&key_c), None);
    assert_eq!(committed.peek(&adjacent_depth), Some(&19));
    assert_eq!(
        depth_load(&pending, &committed, &depth_key(0x4000, 8, 4, format)),
        Some(&20)
    );
    // A depth store marks the chain colour images it
    // overlaps superseded, its own pass's included, and
    // leaves an adjacent image live.
    let ranges = [(0x5000, 128), (0x50c0, 128), (0x5040, 128)];
    let mut live = [true, true, true];
    mark_superseded(&ranges, &mut live, 0x5040, 128);
    assert_eq!(live, [false, true, false]);
}

#[test]
fn guest_state_tables_map_exactly() {
    assert_eq!(compare_op(0), vk::CompareOp::NEVER);
    assert_eq!(compare_op(3), vk::CompareOp::LESS_OR_EQUAL);
    assert_eq!(compare_op(7), vk::CompareOp::ALWAYS);
    assert_eq!(stencil_op(2), vk::StencilOp::REPLACE);
    assert_eq!(stencil_op(6), vk::StencilOp::INCREMENT_AND_WRAP);
    assert_eq!(blend_factor(10), Some(vk::BlendFactor::SRC_ALPHA_SATURATE));
    assert_eq!(blend_factor(11), None);
    assert_eq!(
        blend_component(0, 11, 11),
        Some((
            vk::BlendFactor::ONE,
            vk::BlendFactor::ZERO,
            vk::BlendOp::ADD
        ))
    );
    assert_eq!(
        blend_component(4, 11, 11),
        Some((vk::BlendFactor::ONE, vk::BlendFactor::ONE, vk::BlendOp::MIN))
    );
    assert_eq!(blend_component(6, 1, 1), None);
    // Alpha is the low colour-mask bit.
    assert_eq!(colour_write_mask(0x1, true), vk::ColorComponentFlags::A);
    assert_eq!(
        colour_write_mask(0xe, true),
        vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B
    );
    assert_eq!(
        colour_write_mask(0xf, false),
        vk::ColorComponentFlags::empty()
    );
    assert_eq!(cull_flags(1), Some(vk::CullModeFlags::BACK));
    assert_eq!(cull_flags(2), Some(vk::CullModeFlags::FRONT));
    assert_eq!(cull_flags(3), None);
    assert_eq!(
        address_mode(1),
        Some(vk::SamplerAddressMode::MIRRORED_REPEAT)
    );
    // Border modes clamp or repeat like the wgpu path; only an
    // out-of-range mode refuses.
    assert_eq!(address_mode(4), Some(vk::SamplerAddressMode::REPEAT));
    assert_eq!(address_mode(5), Some(vk::SamplerAddressMode::CLAMP_TO_EDGE));
    assert_eq!(address_mode(8), None);
    let attach = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
    assert_eq!(
        choose_gxm_depth_format(&[
            (vk::Format::D32_SFLOAT, attach),
            (vk::Format::D24_UNORM_S8_UINT, attach),
        ]),
        Some(vk::Format::D24_UNORM_S8_UINT)
    );
}

#[test]
fn chain_shape_and_substitution_are_exact() {
    let first = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    // A second pass into the exact same target composes onto
    // the first pass's image instead of clearing over it.
    let same = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    assert_eq!(chain_shape(&[first.clone(), same]), Ok(()));
    // The same address under a different extent or pitch
    // reinterprets the image: refused. Under another format at
    // the same extent and pitch it is a new surface over the
    // same bytes and clears instead of composing.
    for mutate in [
        (|target: &mut RttTarget| target.height = 2) as fn(&mut RttTarget),
        |target: &mut RttTarget| target.stride_px = 16,
    ] {
        let mut reinterpreted = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
        mutate(reinterpreted.target.as_mut().expect("target"));
        assert_eq!(
            chain_shape(&[first.clone(), reinterpreted]),
            Err(IneligibleReason::ChainShape)
        );
    }
    let mut reformatted = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    reformatted.target.as_mut().expect("target").format = 0x1100_0000;
    assert_eq!(chain_shape(&[first.clone(), reformatted]), Ok(()));
    // The measured reinterpreted samples: a 720-wide raw64
    // surface read as 1440 RGBA8 texels, and a 720-wide raw64
    // surface at stride 736 read as 720 RGBA16F texels.
    let sample = |width: u32, texel: TexelSeam, row: u32| {
        let mut draw = textured_draw(2, 0.25, 0.75);
        let mut tex = Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0]
            .tex
            .clone();
        tex.data_addr = 0x1000;
        tex.width = width;
        tex.height = 408;
        tex.texel = texel;
        tex.base_format = match texel {
            TexelSeam::Rgba8 => 0x0c,
            TexelSeam::Rgba16Float => 0x1b,
            TexelSeam::Rg32Float => 0x1e,
        };
        tex.row_bytes = row;
        tex.guest_bytes_unwritten = true;
        tex
    };
    assert!(exact_sample(
        &sample(1440, TexelSeam::Rgba8, 5760),
        0x1000,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    assert!(exact_sample(
        &sample(720, TexelSeam::Rgba16Float, 5760),
        0x1000,
        720,
        408,
        720,
        0x0100_0000,
        false
    ));
    // At a padded guest pitch the descriptor's row is that
    // pitch, and the tight rows still match.
    assert!(exact_sample(
        &sample(720, TexelSeam::Rgba16Float, 5888),
        0x1000,
        720,
        408,
        736,
        0x0100_0000,
        false
    ));
    // A narrower window of the surface is exact too; a row
    // pitch under the descriptor's own tight row is not a
    // spelling of anything and refuses.
    assert!(exact_sample(
        &sample(720, TexelSeam::Rgba8, 2880),
        0x1000,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    assert!(!exact_sample(
        &sample(720, TexelSeam::Rgba8, 1440),
        0x1000,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    // An empty intermediate pass leaves its surface untouched on
    // hardware; clearing it here would invent pixels.
    let mut empty = scene(vec![]);
    empty.target.as_mut().expect("target").data_addr = 0x3000;
    assert_eq!(
        chain_shape(&[empty, first.clone()]),
        Err(IneligibleReason::ChainShape)
    );
    // Sampling the earlier target substitutes an exact
    // spelling of it - the whole surface or a window of it.
    // Written guest bytes do not refuse: the earlier pass
    // in this chain rendered the surface, so the chain
    // proves which surface the address names.
    let composite = |width: u32, height: u32, unwritten: bool| {
        let mut draw = textured_draw(2, 0.25, 0.75);
        let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = width;
        tex.height = height;
        tex.rgba = Texels::ready(vec![0; width as usize * height as usize * 4]);
        tex.guest_bytes_unwritten = unwritten;
        tex.base_format = 0x0c;
        tex.row_bytes = width * 4;
        tex.gamma = true;
        let mut scene = scene(vec![draw]);
        scene.target.as_mut().expect("target").data_addr = 0x3000;
        scene
    };
    assert_eq!(chain_shape(&[first.clone(), composite(2, 1, true)]), Ok(()));
    assert_eq!(
        chain_shape(&[first.clone(), composite(8, 4, false)]),
        Ok(())
    );
    let chain = [first.clone(), composite(8, 4, true)];
    assert_eq!(chain_shape(&chain), Ok(()));
    // Substitution carries the rendered pixels and clears the
    // stale-bytes witness, keeping the binding's gamma mode.
    let rendered = [GxmChainTarget {
        data_addr: 0x1000,
        width: 8,
        height: 4,
        stride_px: 8,
        format: 0,
        gamma: false,
        rgba: [255, 0, 0, 255].repeat(32).into(),
        depth_writeback: None,
    }];
    let substituted =
        substitute_cpu(&chain[1], &rendered, &[true], &mut RetainedTargets::new())
            .expect("exact");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert_eq!(&tex.rgba[..4], &[255, 0, 0, 255]);
    assert!(!tex.guest_bytes_unwritten);
    assert!(tex.gamma);
    // A target composed into twice substitutes its latest
    // image, never the first pass's.
    let composed = [
        rendered[0].clone(),
        GxmChainTarget {
            rgba: [0, 255, 0, 255].repeat(32).into(),
            ..rendered[0].clone()
        },
    ];
    let substituted = substitute_cpu(
        &chain[1],
        &composed,
        &[true, true],
        &mut RetainedTargets::new(),
    )
            .expect("exact");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert_eq!(&tex.rgba[..4], &[0, 255, 0, 255]);
    // A later pass reformatting the same address overwrites
    // its tight rows over the older surface: a spelling of
    // the older format reads the overlay, the reformatted
    // pass's bytes where it wrote and the older bytes
    // elsewhere, never the replaced image whole.
    let reformatted_rendered = [
        rendered[0].clone(),
        GxmChainTarget {
            format: 0x1100_0000,
            rgba: [0, 255, 0, 255, 9, 9, 9, 9].repeat(32).into(),
            ..rendered[0].clone()
        },
    ];
    let substituted = substitute_cpu(
        &chain[1],
        &reformatted_rendered,
        &[true, true],
        &mut RetainedTargets::new(),
    )
    .expect("overlay exact");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert_eq!(&tex.rgba[..], &[0, 255, 0, 255, 9, 9, 9, 9].repeat(16)[..]);
    // A target a later depth store superseded no longer
    // substitutes: the sample keeps its guest bytes rather
    // than the image the depth write replaced.
    let substituted =
        substitute_cpu(&chain[1], &rendered, &[false], &mut RetainedTargets::new())
    .expect("exact");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert!(tex.rgba.iter().all(|byte| *byte == 0));
    assert!(tex.guest_bytes_unwritten);
    // Across frames, a sample of a target an earlier frame
    // rendered substitutes its retained image when the guest
    // bytes were never written; written guest bytes stand.
    let mut retained = RetainedTargets::new();
    record_cpu(&mut retained, (0x1000, 8, 4, 8, 0, false), [0, 0, 255, 255].repeat(32).into());
    let substituted = substitute_cpu(&chain[1], &[], &[], &mut retained).expect("exact");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert_eq!(&tex.rgba[..4], &[0, 0, 255, 255]);
    assert!(!tex.guest_bytes_unwritten);
    let written = composite(8, 4, false);
    let substituted = substitute_cpu(&written, &[], &[], &mut retained).expect("exact");
    assert!(
        substituted.draws[0]
            .gxp
            .as_ref()
            .expect("gxp")
            .textures[0]
            .tex
            .rgba
            .iter()
            .all(|byte| *byte == 0)
    );
    // The measured G-buffer chain: a raw64 pass with its
    // depth plane, the half-float target allocated beside
    // that plane, then a pass sampling both. Neither sample
    // is claimed by the neighbouring surface allocated after
    // it; the latest pass that claims each texture is the
    // one that answers it exactly.
    let mut gbuffer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    {
        let target = gbuffer.target.as_mut().expect("target");
        target.data_addr = 0x8ac5_fec0;
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
        target.format = 0x1100_0000;
    }
    gbuffer.depth_addr = 0x8a8d_ee00;
    let mut neighbour = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    {
        let target = neighbour.target.as_mut().expect("target");
        target.data_addr = 0x8aa0_9e00;
        target.width = 720;
        target.height = 408;
        target.stride_px = 736;
        target.format = 0x0100_0000;
    }
    let mut reader = composite(720, 408, true);
    reader.target.as_mut().expect("target").data_addr = 0x8a1c_0000;
    {
        let gxp = reader.draws[0].gxp.as_mut().expect("gxp");
        let mut textures = gxp.textures.to_vec();
        let depth_tex = &mut textures[0].tex;
        depth_tex.data_addr = 0x8a8d_ee00;
        depth_tex.base_format = 0x15;
        depth_tex.row_bytes = 2944;
        depth_tex.gamma = false;
        let mut colour = textures[0].clone();
        colour.tex.data_addr = 0x8aa0_9e00;
        colour.tex.base_format = 0x1b;
        colour.tex.texel = TexelSeam::Rgba16Float;
        colour.tex.row_bytes = 5760;
        textures.push(colour);
        gxp.textures = textures.into();
    }
    assert_eq!(chain_shape(&[gbuffer, neighbour, reader]), Ok(()));
    // Sampling an earlier depth plane through a colour
    // descriptor is not the plane sample: refused.
    let mut depth_first = first.clone();
    depth_first.depth_addr = 0x4000;
    let mut depth_sample = composite(8, 4, true);
    Arc::make_mut(&mut depth_sample.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .data_addr = 0x4000;
    assert_eq!(
        chain_shape(&[depth_first, depth_sample]),
        Err(IneligibleReason::Texture)
    );
    // A texture offset into the earlier depth plane refuses too.
    let mut depth_offset = composite(8, 4, true);
    Arc::make_mut(&mut depth_offset.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .data_addr = 0x4040;
    let mut depth_first = first.clone();
    depth_first.depth_addr = 0x4000;
    assert_eq!(
        chain_shape(&[depth_first, depth_offset]),
        Err(IneligibleReason::Texture)
    );
    // Distinct but overlapping targets compose: refused.
    let mut tile = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    tile.target.as_mut().expect("target").data_addr = 0x1040;
    assert_eq!(
        chain_shape(&[first.clone(), tile]),
        Err(IneligibleReason::ChainShape)
    );
    // A swizzled spelling reconstructs through the guest
    // byte space: the selector permutes the decoded lanes,
    // and a swizzle word whose selector is zero is the
    // identity spelling whatever its other bits hold.
    for swizzle in [1, 1 << 12] {
        let mut reinterpreted = composite(8, 4, true);
        Arc::make_mut(&mut reinterpreted.draws[0].gxp.as_mut().expect("gxp").textures)[0]
            .tex
            .swizzle = swizzle;
        assert_eq!(
            chain_shape(&[first.clone(), reinterpreted]),
            Ok(()),
            "swizzle {swizzle:#x}"
        );
    }
    // A narrower base format is a spelling of the same
    // bytes at another texel width, and a padded
    // descriptor pitch walks the guest byte space: both
    // exact while their span stays in the surface. A row
    // pitch under the descriptor's tight row, or a span
    // past the surface and one guest row, names bytes the
    // target does not hold. Refused.
    let mut narrower = composite(8, 4, true);
    Arc::make_mut(&mut narrower.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .base_format = 0x07;
    assert_eq!(chain_shape(&[first.clone(), narrower]), Ok(()));
    let mut padded = composite(8, 4, true);
    Arc::make_mut(&mut padded.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .row_bytes = 40;
    assert_eq!(chain_shape(&[first.clone(), padded]), Ok(()));
    for mutate in [
        (|tex: &mut GxmTexture| tex.row_bytes = 64) as fn(&mut GxmTexture),
        |tex: &mut GxmTexture| tex.row_bytes = 16,
    ] {
        let mut bound = composite(8, 4, true);
        mutate(&mut Arc::make_mut(&mut bound.draws[0].gxp.as_mut().expect("gxp").textures)[0].tex);
        assert_eq!(
            chain_shape(&[first.clone(), bound]),
            Err(IneligibleReason::Texture)
        );
    }
    // A scene whose draws all skip is exactly its clear and is
    // never drawn or written back as a target.
    let mut skipped = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    skipped.draws[0].gxp.as_mut().expect("gxp").index_count = 0;
    assert_eq!(
        chain_shape(&[skipped]),
        Err(IneligibleReason::ChainShape)
    );
    // The live builder leaves the fixed-function count at zero
    // for shader draws; the GXP count is the draw's own.
    assert_eq!(effective_index_count(&first.draws[0]), 3);
    assert!(scene_draws_anything(&first, 8, 4));
}

/// One surface's exact spelling, through the overlay
/// predicate the chain judges with.
fn exact_sample(
    texture: &GxmTexture,
    addr: u32,
    width: u32,
    height: u32,
    stride_px: u32,
    format: u32,
    gamma: bool,
) -> bool {
    exact_overlay_sample(
        texture,
        &[TargetSurface {
            addr,
            width,
            height,
            stride_px,
            format,
            gamma,
        }],
    )
}

/// The descriptor the core builder actually builds for the
/// measured word view of a 720x408 F32F32 G-buffer: a
/// 1440x408 U8U8U8U8 texture at the surface's address and
/// pitch. Every field is the builder's, not an idealised
/// spelling: `decoded_texture_shape` gives the extent and
/// the RGBA8 seam for base format 0x0c, `row_bytes` is the
/// capture stride, `compressed` and `planar_yuv` are `None`
/// because 0x0c is neither a block/PVRTC nor a YUV format,
/// and `raw` is the identity linear expansion `raw_source`
/// attaches to every single-face 0x0c texture - guest bytes
/// in, same bytes out, at the descriptor's own pitch.
fn builder_word_view() -> GxmTexture {
    let mut tex = textured_draw(2, 0.25, 0.75).gxp.expect("gxp").textures[0]
        .tex
        .clone();
    tex.data_addr = 0x8ac5_fec0;
    tex.width = 1440;
    tex.height = 408;
    tex.faces = 1;
    tex.rgba = Texels::ready(vec![0; 1440 * 408 * 4]);
    tex.texel = TexelSeam::Rgba8;
    tex.base_format = 0x0c;
    tex.swizzle = 0;
    tex.guest_bytes_unwritten = true;
    tex.row_bytes = 5760;
    tex.gamma = false;
    tex.levels = 1;
    tex.mip_filter = 0;
    tex.compressed = None;
    tex.planar_yuv = None;
    tex.raw = Some(GpuRawExpand {
        src: vec![0; 5760 * 408].into(),
        width: 1440,
        height: 408,
        levels: 1,
        swizzle: 0,
        src_levels: vec![SrcLevel {
            byte_offset: 0,
            width: 1440,
            height: 408,
            blocks_x: 5760 / 4,
            blocks_y: 408,
            padded_x: 1440,
            padded_y: 408,
            swizzled: false,
        }],
        codec: None,
    });
    tex
}

#[test]
fn a_reformatted_surface_overlays_the_bytes_it_replaced() {
    // The logged chain: a 720x408 raw64 pass, a later pass
    // reformatting the same address, extent and stride as
    // gamma U8U8U8U8, then a reader sampling the old
    // 1440x408 word view. The reformatted pass overwrites
    // the first half of the guest byte space; the raw64
    // bytes remain in the second half, and the descriptor
    // reads the overlay of the two in pass order.
    let surface = |format: u32, gamma: bool| {
        let mut scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        let target = scene.target.as_mut().expect("target");
        target.data_addr = 0x8ac5_fec0;
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
        target.format = format;
        target.gamma = gamma;
        scene
    };
    let raw = surface(0x1100_0000, false);
    let reformatted = surface(0, true);
    let mut reader_draw = textured_draw(2, 0.25, 0.75);
    let mut tex = builder_word_view();
    tex.gamma = true;
    Arc::make_mut(&mut reader_draw.gxp.as_mut().expect("gxp").textures)[0].tex = tex;
    let mut reader = scene(vec![reader_draw]);
    reader.target.as_mut().expect("target").data_addr = 0x8a1c_0000;
    assert_eq!(
        chain_shape(&[raw.clone(), reformatted.clone(), reader.clone()]),
        Ok(())
    );
    // Without the raw64 pass under it the descriptor's
    // second half names bytes no surface wrote: refused.
    assert_eq!(
        chain_shape(&[reformatted.clone(), reader.clone()]),
        Err(IneligibleReason::Texture)
    );
    let raw_bytes: Vec<u8> = (0..720 * 408 * 8).map(|i| (i * 7 + 3) as u8).collect();
    let reformatted_bytes: Vec<u8> = (0..720 * 408 * 4).map(|i| (i * 5 + 1) as u8).collect();
    let rendered = [
        GxmChainTarget {
            data_addr: 0x8ac5_fec0,
            width: 720,
            height: 408,
            stride_px: 720,
            format: 0x1100_0000,
            gamma: false,
            rgba: raw_bytes.clone().into(),
            depth_writeback: None,
        },
        GxmChainTarget {
            data_addr: 0x8ac5_fec0,
            width: 720,
            height: 408,
            stride_px: 720,
            format: 0,
            gamma: true,
            rgba: reformatted_bytes.clone().into(),
            depth_writeback: None,
        },
    ];
    let substituted = substitute_cpu(
        &reader,
        &rendered,
        &[true, true],
        &mut RetainedTargets::new(),
    )
    .expect("overlay exact");
    let tex = &substituted.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
    let mut expected = reformatted_bytes;
    expected.extend_from_slice(&raw_bytes[720 * 408 * 4..]);
    assert_eq!(&tex.rgba[..], &expected[..]);
    assert!(!tex.guest_bytes_unwritten);
    // The reformatted surface alone cannot answer the
    // descriptor, in substitution as in chain shape.
    assert!(matches!(
        substitute_cpu(
            &reader,
            &rendered[1..],
            &[true],
            &mut RetainedTargets::new()
        ),
        Err(IneligibleReason::Texture)
    ));
}

#[test]
fn overlay_keeps_earlier_bytes_where_a_later_surface_did_not_write() {
    // An 8x2 surface, then a narrower 4x2 surface at the
    // same address and pitch: the later tight rows cover
    // the first half of each guest row, and the earlier
    // bytes remain in the second half, which is the later
    // surface's pitch padding.
    let tex = byte_view(0x1000, 8, 2, 0x0c, 0, 32);
    let earlier = TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 2,
        stride_px: 8,
        format: 0,
        gamma: false,
    };
    let later = TargetSurface {
        width: 4,
        ..earlier
    };
    assert!(exact_overlay_sample(&tex, &[earlier, later]));
    let earlier_bytes: Vec<u8> = (0..64).collect();
    let later_bytes: Vec<u8> = (200..232).collect();
    let bytes = overlay_sample_bytes(
        &tex,
        &[(earlier, &earlier_bytes), (later, &later_bytes)],
    )
    .expect("overlay exact");
    let mut expected = Vec::new();
    expected.extend_from_slice(&later_bytes[..16]);
    expected.extend_from_slice(&earlier_bytes[16..32]);
    expected.extend_from_slice(&later_bytes[16..]);
    expected.extend_from_slice(&earlier_bytes[48..]);
    assert_eq!(bytes, expected);
    // A descriptor reaching past every surface and the one
    // guest row of zero grace past each end names bytes
    // nothing wrote: refused, in predicate and bytes alike.
    let mut taller = tex.clone();
    taller.height = 4;
    assert!(!exact_overlay_sample(&taller, &[earlier, later]));
    assert!(overlay_sample_bytes(
        &taller,
        &[(earlier, &earlier_bytes), (later, &later_bytes)]
    )
    .is_none());
    // Written guest bytes are the overlay's to replace:
    // the surfaces are this chain's own earlier passes.
    let mut written = tex;
    written.guest_bytes_unwritten = false;
    assert!(exact_overlay_sample(&written, &[earlier, later]));
}

#[test]
fn a_float_target_sample_needs_its_whole_readback() {
    // The logged neighbour: a 720x408 F16F16F16F16 surface
    // at stride 736, sampled as 720 RGBA16F texels at a
    // tight row. Its attachment is eight bytes a texel, so
    // the readback the sample reconstructs from is the
    // whole 2,350,080 bytes; half of it, the size a
    // four-byte assumption allocated, is not its surface.
    let tex = byte_view(0x8aa0_9e00, 720, 408, 0x1b, 0, 5760);
    assert!(exact_sample(
        &tex, 0x8aa0_9e00, 720, 408, 736, 0x0100_0000, false
    ));
    let readback: Vec<u8> = (0..720 * 408 * 8).map(|i| (i * 3 + 1) as u8).collect();
    let bytes = target_sample_bytes(
        &tex,
        0x8aa0_9e00,
        720,
        408,
        736,
        0x0100_0000,
        false,
        &readback,
    )
    .expect("whole readback");
    // The descriptor's tight rows walk the guest pitch:
    // row one reads the first row's padding as zero, then
    // the second row, as the single-surface spelling has.
    assert_eq!(&bytes[..5760], &readback[..5760]);
    assert!(bytes[5760..5760 + 128].iter().all(|byte| *byte == 0));
    assert_eq!(&bytes[5760 + 128..5760 * 2], &readback[5760..5760 + 5632]);
    assert!(target_sample_bytes(
        &tex,
        0x8aa0_9e00,
        720,
        408,
        736,
        0x0100_0000,
        false,
        &readback[..720 * 408 * 4],
    )
    .is_none());
}

#[test]
fn exact_target_sample_accepts_the_descriptor_the_builder_builds() {
    let tex = builder_word_view();
    // The F32F32 surface it views: 720x408 at stride 720,
    // eight guest bytes a pixel, so its guest pitch and the
    // texture's row are the same 5760 bytes.
    assert!(exact_sample(
        &tex,
        0x8ac5_fec0,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    // The same view at a padded pitch against a surface
    // pitch that holds its span: the descriptor's rows run
    // at their own pitch through the guest byte space, and
    // reconstruction maps each byte to the surface row and
    // column it names.
    let mut padded = tex.clone();
    padded.row_bytes = 8192;
    padded.raw.as_mut().expect("raw").src_levels[0].blocks_x = 8192 / 4;
    assert!(exact_sample(
        &padded,
        0x8ac5_fec0,
        720,
        408,
        1024,
        0x1100_0000,
        false
    ));
    // Against the tighter surface pitch the same padded
    // descriptor spans past the surface and one guest row:
    // its later rows name memory the target does not hold,
    // so it refuses rather than inventing zeroes for them.
    assert!(!exact_sample(
        &padded,
        0x8ac5_fec0,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    assert!(exact_sample(
        &tex,
        0x8ac5_fec0,
        720,
        408,
        1024,
        0x1100_0000,
        false
    ));
    // The two spellings a phone log refused whole: the
    // second word of the same G-buffer at base+4, spelled
    // S8S8S8S8, and the float view at a tight row against
    // the surface's padded guest pitch.
    let mut word = tex.clone();
    word.data_addr += 4;
    word.base_format = 0x0d;
    assert!(exact_sample(
        &word,
        0x8ac5_fec0,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    let mut float = tex.clone();
    float.width = 720;
    float.texel = TexelSeam::Rgba16Float;
    float.base_format = 0x1b;
    float.raw = None;
    assert!(exact_sample(
        &float,
        0x8ac5_fec0,
        720,
        408,
        736,
        0x0100_0000,
        false
    ));
    // Past the slack, or wider in bytes than the surface, is
    // another allocation, not this target.
    let mut far = word.clone();
    far.data_addr += TARGET_SAMPLE_SLACK;
    assert!(!exact_sample(
        &far,
        0x8ac5_fec0,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    // A raw payload spelling anything but the identity
    // linear layout refuses: Morton addressing, a channel
    // permutation, or a block codec would each read the
    // surface's bytes as different texels.
    for mutate in [
        (|tex: &mut GxmTexture| {
            tex.raw.as_mut().expect("raw").src_levels[0].swizzled = true;
        }) as fn(&mut GxmTexture),
        |tex: &mut GxmTexture| tex.raw.as_mut().expect("raw").swizzle = 1,
        |tex: &mut GxmTexture| {
            tex.raw.as_mut().expect("raw").codec = Some(SourceCodec::Bc { base_format: 0x85 });
        },
        |tex: &mut GxmTexture| tex.raw.as_mut().expect("raw").src_levels[0].blocks_x = 720,
    ] {
        let mut bound = tex.clone();
        mutate(&mut bound);
        assert!(!exact_sample(
            &bound,
            0x8ac5_fec0,
            720,
            408,
            720,
            0x1100_0000,
            false
        ));
    }
    // Substitution replaces the guest-byte payloads with
    // the rendered image: nothing downstream may expand
    // the stale guest bytes the raw plan still names.
    let mut draw = textured_draw(2, 0.25, 0.75);
    Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex = tex;
    let mut composite = scene(vec![draw]);
    composite.target.as_mut().expect("target").data_addr = 0x3000;
    let rendered = [GxmChainTarget {
        data_addr: 0x8ac5_fec0,
        width: 720,
        height: 408,
        stride_px: 720,
        format: 0x1100_0000,
        gamma: false,
        rgba: vec![7; 720 * 408 * 8].into(),
        depth_writeback: None,
    }];
    let substituted =
        substitute_cpu(&composite, &rendered, &[true], &mut RetainedTargets::new())
            .expect("exact");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert!(tex.raw.is_none());
    assert!(tex.compressed.is_none());
    assert!(tex.planar_yuv.is_none());
    assert_eq!(tex.rgba.len(), 1440 * 408 * 4);
    assert!(tex.rgba.iter().all(|byte| *byte == 7));
    assert_eq!(tex.row_bytes, 5760);
}

#[test]
fn target_sample_bytes_reconstructs_offset_and_padded_views() {
    // A 4x2 raw64 surface, tight rows of 32 bytes.
    let readback: Vec<u8> = (0..64).collect();
    let mut word = builder_word_view();
    word.data_addr = 0x1004;
    word.width = 8;
    word.height = 2;
    word.base_format = 0x0d;
    word.row_bytes = 32;
    let raw = word.raw.as_mut().expect("raw");
    raw.width = 8;
    raw.height = 2;
    raw.src_levels[0].width = 8;
    raw.src_levels[0].height = 2;
    raw.src_levels[0].blocks_x = 8;
    raw.src_levels[0].blocks_y = 2;
    raw.src_levels[0].padded_x = 8;
    raw.src_levels[0].padded_y = 2;
    // At base+4 each row is the surface row shifted one
    // texel, its last texel the next row's first word; the
    // final texel lies past the surface and reads zero.
    let bytes = target_sample_bytes(&word, 0x1000, 4, 2, 4, 0x1100_0000, false, &readback)
        .expect("word view");
    let mut expected: Vec<u8> = (4..36).collect();
    expected.extend(36..64);
    expected.extend([0; 4]);
    assert_eq!(bytes, expected);
    // The float view at a tight row against a padded guest
    // pitch (stride 5, pitch 40): its second row reads the
    // first row's padding as zero, then the second row.
    let mut float = word.clone();
    float.data_addr = 0x1000;
    float.width = 4;
    float.texel = TexelSeam::Rgba16Float;
    float.base_format = 0x1b;
    float.raw = None;
    let bytes = target_sample_bytes(&float, 0x1000, 4, 2, 5, 0x0100_0000, false, &readback)
        .expect("float view");
    let mut expected: Vec<u8> = (0..32).collect();
    expected.extend([0; 8]);
    expected.extend(32..56);
    assert_eq!(bytes, expected);
}

/// A descriptor over `addr` with the builder's fields,
/// spelled as the arguments name it and carrying no raw
/// plan: the shapes the byte-space reconstruction serves
/// beyond the identity word view.
fn byte_view(
    addr: u32,
    width: u32,
    height: u32,
    base_format: u32,
    swizzle: u32,
    row_bytes: u32,
) -> GxmTexture {
    let mut tex = builder_word_view();
    tex.data_addr = addr;
    tex.width = width;
    tex.height = height;
    tex.base_format = base_format;
    tex.swizzle = swizzle;
    tex.row_bytes = row_bytes;
    tex.texel = match base_format {
        0x1b => TexelSeam::Rgba16Float,
        0x1e => TexelSeam::Rg32Float,
        _ => TexelSeam::Rgba8,
    };
    tex.raw = None;
    tex
}

#[test]
fn target_sample_bytes_reconstructs_the_logged_shapes() {
    // A 720x408 U2F10F10F10 target sampled as its own
    // texture form: the guest pixel is four bytes under an
    // eight-byte float attachment, so the identity readback
    // could never spell it. The attachment holds
    // (x parity, 1/2, 1/4, 1) in halves; the packed guest
    // word decodes back to those values as bytes.
    let tex = byte_view(0x8a7c_0000, 720, 408, 0x9a, 0, 2880);
    assert!(exact_sample(
        &tex, 0x8a7c_0000, 720, 408, 720, 0x4100_0000, false
    ));
    let mut readback = Vec::with_capacity(720 * 408 * 8);
    for _y in 0..408 {
        for x in 0..720 {
            let r: u16 = if x % 2 == 0 { 0x3c00 } else { 0 };
            for half in [r, 0x3800, 0x3400, 0x3c00] {
                readback.extend_from_slice(&half.to_le_bytes());
            }
        }
    }
    let bytes = target_sample_bytes(
        &tex, 0x8a7c_0000, 720, 408, 720, 0x4100_0000, false, &readback,
    )
    .expect("packed float view");
    let mut expected = Vec::with_capacity(720 * 408 * 4);
    for _y in 0..408 {
        for x in 0..720 {
            expected.extend_from_slice(&[if x % 2 == 0 { 255 } else { 0 }, 128, 64, 255]);
        }
    }
    assert_eq!(bytes, expected);

    // The same packed-float view at quarter extent with
    // written guest bytes: an earlier pass in this chain
    // rendered the surface, so the chain proves which
    // surface the address names and the stale guest bytes
    // (a previous frame's writeback) do not refuse it.
    let mut tex = byte_view(0x8b22_27c0, 180, 102, 0x9a, 0, 736);
    tex.guest_bytes_unwritten = false;
    assert!(exact_sample(
        &tex, 0x8b22_27c0, 180, 102, 184, 0x4100_0000, false
    ));

    // A 360x204 U8 target sampled as U8 with selector 1
    // (000R): one guest byte a pixel under a four-byte
    // attachment, the value in red and zero elsewhere.
    // Only the attachment's red channel is the guest byte;
    // the other channels are not part of the surface.
    let tex = byte_view(0x8b21_08c0, 360, 204, 0x00, 0x1000, 360);
    assert!(exact_sample(
        &tex, 0x8b21_08c0, 360, 204, 360, 0x8080_0000, false
    ));
    let mut readback = Vec::with_capacity(360 * 204 * 4);
    for y in 0..204u32 {
        for x in 0..360u32 {
            readback.extend_from_slice(&[((x + y) % 256) as u8, 9, 9, 9]);
        }
    }
    let bytes = target_sample_bytes(
        &tex, 0x8b21_08c0, 360, 204, 360, 0x8080_0000, false, &readback,
    )
    .expect("single channel view");
    let mut expected = Vec::with_capacity(360 * 204 * 4);
    for y in 0..204u32 {
        for x in 0..360u32 {
            expected.extend_from_slice(&[((x + y) % 256) as u8, 0, 0, 0]);
        }
    }
    assert_eq!(bytes, expected);
}

#[test]
fn target_sample_bytes_crosses_texel_widths_and_swizzles() {
    // Wider descriptor texels than guest pixels: an 8x2 U8
    // surface read as 2x2 U8U8U8U8, each texel four
    // consecutive guest bytes.
    let tex = byte_view(0x1000, 2, 2, 0x0c, 0, 8);
    let readback: Vec<u8> = (1..=16).flat_map(|v| [v, 0, 0, 255]).collect();
    let bytes = target_sample_bytes(&tex, 0x1000, 8, 2, 8, 0x8080_0000, false, &readback)
        .expect("wide view");
    assert_eq!(
        bytes,
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    );
    // Narrower descriptor texels: a 2x1 U8U8U8U8 surface
    // read as 8x1 U8 RRRR, each guest byte its own texel.
    let tex = byte_view(0x1000, 8, 1, 0x00, 3 << 12, 8);
    let readback = vec![10, 20, 30, 40, 50, 60, 70, 80];
    let bytes = target_sample_bytes(&tex, 0x1000, 2, 1, 2, 0, false, &readback)
        .expect("narrow view");
    let expected: Vec<u8> = [10, 20, 30, 40, 50, 60, 70, 80]
        .iter()
        .flat_map(|v| [*v, *v, *v, *v])
        .collect();
    assert_eq!(bytes, expected);
    // SWIZZLE4 permutes the decoded lanes: selector 1
    // (ARGB) swaps red and blue of the guest bytes.
    let tex = byte_view(0x1000, 2, 1, 0x0c, 1 << 12, 8);
    let bytes = target_sample_bytes(&tex, 0x1000, 2, 1, 2, 0, false, &readback)
        .expect("swizzled view");
    assert_eq!(bytes, [30, 20, 10, 40, 70, 60, 50, 80]);
    // The colour selector permutes the guest bytes the
    // other way: an ARGB surface's memory is BGRA order,
    // so its own texture form reads the rendered colour
    // and the ABGR form reads it swapped.
    let readback = vec![10, 20, 30, 40];
    let argb = 0x0010_0000;
    let tex = byte_view(0x1000, 1, 1, 0x0c, 1 << 12, 4);
    let bytes = target_sample_bytes(&tex, 0x1000, 1, 1, 1, argb, false, &readback)
        .expect("argb surface, argb view");
    assert_eq!(bytes, [10, 20, 30, 40]);
    let tex = byte_view(0x1000, 1, 1, 0x0c, 0, 4);
    let bytes = target_sample_bytes(&tex, 0x1000, 1, 1, 1, argb, false, &readback)
        .expect("argb surface, abgr view");
    assert_eq!(bytes, [30, 20, 10, 40]);
    // The three-byte surface: U8U8U8 at a 12-byte guest
    // pitch, sampled as its own texture form.
    let tex = byte_view(0x1000, 4, 2, 0x98, 0, 12);
    let readback: Vec<u8> = (0..8).flat_map(|i| [i * 3, i * 3 + 1, i * 3 + 2, 9]).collect();
    let bytes =
        target_sample_bytes(&tex, 0x1000, 4, 2, 4, 0x1000_0000, false, &readback)
            .expect("three byte view");
    let expected: Vec<u8> = (0..8).flat_map(|i| [i * 3, i * 3 + 1, i * 3 + 2, 255]).collect();
    assert_eq!(bytes, expected);
    // A descriptor taller than the surface whose span
    // still fits: the row past the surface reads zero.
    let tex = byte_view(0x1000, 8, 5, 0x0c, 0, 32);
    let readback = vec![7u8; 8 * 4 * 4];
    let bytes = target_sample_bytes(&tex, 0x1000, 8, 4, 8, 0, false, &readback)
        .expect("taller view");
    assert_eq!(&bytes[..8 * 4 * 4], &readback[..]);
    assert!(bytes[8 * 4 * 4..].iter().all(|byte| *byte == 0));
    // Any byte offset within the slack, not only a texel
    // boundary: one byte into the surface.
    let tex = byte_view(0x1001, 1, 1, 0x0c, 0, 4);
    let bytes = target_sample_bytes(&tex, 0x1000, 2, 1, 2, 0, false, &[10, 20, 30, 40, 50, 60, 70, 80])
        .expect("offset view");
    assert_eq!(bytes, [20, 30, 40, 50]);
}

#[test]
fn exact_target_sample_refuses_what_reconstruction_cannot_honour() {
    // The base spelling every mutation breaks: 8x4
    // U8U8U8U8 over the same surface.
    let base = byte_view(0x1000, 8, 4, 0x0c, 0, 32);
    assert!(exact_sample(&base, 0x1000, 8, 4, 8, 0, false));
    for mutate in [
        // A cube, a pitch under the tight row.
        (|tex: &mut GxmTexture| tex.faces = 6) as fn(&mut GxmTexture),
        |tex: &mut GxmTexture| tex.row_bytes = 16,
        // A span past the surface and one guest row.
        |tex: &mut GxmTexture| tex.height = 6,
        // Block, paletted, planar and unknown descriptor
        // formats are not a byte space.
        |tex: &mut GxmTexture| tex.base_format = 0x85,
        |tex: &mut GxmTexture| tex.base_format = 0x94,
        |tex: &mut GxmTexture| tex.base_format = 0x90,
        |tex: &mut GxmTexture| tex.base_format = 0x20,
        // A seam the builder never decodes the format onto.
        |tex: &mut GxmTexture| tex.texel = TexelSeam::Rgba16Float,
        |tex: &mut GxmTexture| {
            tex.base_format = 0x1b;
            tex.row_bytes = 64;
        },
        |tex: &mut GxmTexture| {
            tex.base_format = 0x1e;
            tex.texel = TexelSeam::Rg32Float;
            tex.swizzle = 1 << 12;
            tex.row_bytes = 64;
        },
    ] {
        let mut bound = base.clone();
        mutate(&mut bound);
        assert!(
            !exact_sample(&bound, 0x1000, 8, 4, 8, 0, false),
            "format {:#x} faces {} row {} height {}",
            bound.base_format,
            bound.faces,
            bound.row_bytes,
            bound.height
        );
    }
    // An unknown colour format has no guest layout to
    // encode into.
    assert!(!exact_sample(
        &base, 0x1000, 8, 4, 8, 0x2000_0000, false
    ));
    // The slack's edge: a 1x1 view a full slack into a
    // surface that holds it is exact, one byte further is
    // another allocation.
    let mut edge = byte_view(0x1000 + TARGET_SAMPLE_SLACK, 1, 1, 0x00, 0, 1);
    assert!(exact_sample(
        &edge, 0x1000, 720, 408, 720, 0x1100_0000, false
    ));
    edge.data_addr += 1;
    assert!(!exact_sample(
        &edge, 0x1000, 720, 408, 720, 0x1100_0000, false
    ));
    // A raw plan carrying the descriptor's own selector is
    // the builder's identity plan; one carrying another
    // selector would permute differently and refuses.
    let mut swizzled = byte_view(0x1000, 8, 4, 0x0c, 1 << 12, 32);
    swizzled.raw = Some(GpuRawExpand {
        src: vec![0; 32 * 4].into(),
        width: 8,
        height: 4,
        levels: 1,
        swizzle: 1,
        src_levels: vec![SrcLevel {
            byte_offset: 0,
            width: 8,
            height: 4,
            blocks_x: 8,
            blocks_y: 4,
            padded_x: 8,
            padded_y: 4,
            swizzled: false,
        }],
        codec: None,
    });
    assert!(exact_sample(&swizzled, 0x1000, 8, 4, 8, 0, false));
    swizzled.raw.as_mut().expect("raw").swizzle = 0;
    assert!(!exact_sample(&swizzled, 0x1000, 8, 4, 8, 0, false));
}

#[test]
fn a_plane_shaped_colour_sample_substitutes_its_target() {
    // The logged single-channel shape in a chain: a U8
    // descriptor is the stencil plane's shape too, but at
    // the colour target's own address it names that
    // surface, and substitution must claim it there rather
    // than leaving it for a depth conversion that holds
    // no such plane.
    let mut textured = textured_draw(2, 0.25, 0.75);
    let tex = &mut Arc::make_mut(&mut textured.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x1000;
    tex.width = 8;
    tex.height = 4;
    tex.base_format = 0x00;
    tex.swizzle = 0x1000;
    tex.row_bytes = 8;
    tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
    tex.guest_bytes_unwritten = true;
    tex.raw = None;
    tex.compressed = None;
    tex.planar_yuv = None;
    let mut composite = scene(vec![textured]);
    composite.target.as_mut().expect("target").data_addr = 0x3000;
    let mut first = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    first.target.as_mut().expect("target").format = 0x8080_0000;
    assert_eq!(chain_shape(&[first, composite.clone()]), Ok(()));
    let rendered = [GxmChainTarget {
        data_addr: 0x1000,
        width: 8,
        height: 4,
        stride_px: 8,
        format: 0x8080_0000,
        gamma: false,
        rgba: (0..32).flat_map(|v| [v, 9, 9, 9]).collect::<Vec<u8>>().into(),
        depth_writeback: None,
    }];
    let substituted =
        substitute_cpu(&composite, &rendered, &[true], &mut RetainedTargets::new())
            .expect("exact");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert!(!tex.guest_bytes_unwritten);
    let expected: Vec<u8> = (0..32).flat_map(|v| [v, 0, 0, 0]).collect();
    assert_eq!(&tex.rgba[..], &expected[..]);
    // The same descriptor at another address is a plane
    // sample again: substitution leaves it for the depth
    // conversion, guest bytes unwritten and all.
    let mut plane = composite;
    Arc::make_mut(&mut plane.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .data_addr = 0x1010;
    let substituted =
        substitute_cpu(&plane, &rendered, &[true], &mut RetainedTargets::new())
            .expect("plane");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert!(tex.guest_bytes_unwritten);
    assert!(tex.rgba.iter().all(|byte| *byte == 0));
}

#[test]
fn depth_sampling_shape_and_conversion_are_exact() {
    // A reader naming the writer's planes by exact descriptor.
    let plane_draw = |addr: u32, base_format: u32, selector: u32, row_bytes: u32| {
        let mut draw = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = 8;
        tex.height = 4;
        tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
        tex.guest_bytes_unwritten = true;
        tex.base_format = base_format;
        tex.swizzle = selector << 12;
        tex.row_bytes = row_bytes;
        draw
    };
    let reader = |draw: GxmDraw| {
        let mut scene = scene(vec![draw]);
        scene.target.as_mut().expect("target").data_addr = 0x3000;
        scene
    };
    let mut writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    writer.depth_addr = 0x4000;
    writer.stencil_addr = 0x5000;
    // F32 and F32M depth, X8U24 depth-stencil and a U8
    // stencil plane each sample exactly.
    for (addr, base, selector, row) in [
        (0x4000, 0x12, 0, 32),
        (0x4000, 0x13, 5, 32),
        (0x4000, 0x15, 1, 32),
        (0x5000, 0x00, 5, 8),
    ] {
        assert_eq!(
            chain_shape(&[
                writer.clone(),
                reader(plane_draw(addr, base, selector, row))
            ]),
            Ok(()),
            "base {base:#x} selector {selector}"
        );
    }
    // A padded pitch is the plane's own stride spelling: the
    // guest rows carry padding the tight converted image
    // replaces, so the texel grid is still exact. Written
    // guest bytes do not refuse a sample of a plane an
    // earlier pass in this chain wrote: the chain itself
    // proves which surface the address names, whatever an
    // earlier frame or allocation left in guest memory.
    for mutate in [
        (|tex: &mut GxmTexture| tex.guest_bytes_unwritten = false) as fn(&mut GxmTexture),
        |tex: &mut GxmTexture| tex.row_bytes = 64,
    ] {
        let mut bound = plane_draw(0x4000, 0x15, 1, 32);
        mutate(&mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex);
        assert_eq!(
            chain_shape(&[writer.clone(), reader(bound)]),
            Ok(())
        );
    }
    // Every inexact spelling refuses whole: gamma decode, a
    // mip chain, a cube, a pitch narrower than the extent,
    // an unestablished X8U24 selector, another extent, and
    // a colour format at the plane.
    for mutate in [
        (|tex: &mut GxmTexture| tex.gamma = true) as fn(&mut GxmTexture),
        |tex: &mut GxmTexture| tex.levels = 2,
        |tex: &mut GxmTexture| tex.faces = 6,
        |tex: &mut GxmTexture| tex.row_bytes = 16,
        |tex: &mut GxmTexture| tex.height = 2,
        |tex: &mut GxmTexture| tex.base_format = 0x0c,
    ] {
        let mut bound = plane_draw(0x4000, 0x12, 0, 32);
        mutate(&mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex);
        assert_eq!(
            chain_shape(&[writer.clone(), reader(bound)]),
            Err(IneligibleReason::Texture)
        );
    }
    assert_eq!(
        chain_shape(&[writer.clone(), reader(plane_draw(0x4000, 0x15, 2, 32))]),
        Err(IneligibleReason::Texture)
    );
    // The plane address inside the writer's colour range
    // still samples the plane: exact depth identity is
    // judged before the colour range that contains it.
    let mut beside = writer.clone();
    beside.depth_addr = 0x1040;
    assert_eq!(
        chain_shape(&[beside, reader(plane_draw(0x1040, 0x12, 0, 32))]),
        Ok(())
    );
    // Colour and depth at one address is ambiguous and
    // refuses, whichever image the binding meant.
    let mut aliased = writer.clone();
    aliased.depth_addr = 0x1000;
    assert_eq!(
        chain_shape(&[aliased, reader(plane_draw(0x1000, 0x12, 0, 32))]),
        Err(IneligibleReason::Texture)
    );
    // The spec table itself: plane, format and selector are
    // read off the descriptor, nothing else.
    let bound = plane_draw(0x5000, 0x00, 7, 8);
    assert_eq!(
        depth_sample_shape(&bound.gxp.as_ref().expect("gxp").textures[0].tex, true),
        Some(DepthSampleSpec {
            plane: DepthPlane::Stencil,
            base_format: 0x00,
            selector: 7,
        })
    );
    // Every conversion shader translates, and the routing
    // spells the guest texel: SWIZZLE1 for the single lanes,
    // SD/DS over a 24-bit depth for X8U24.
    for (plane, base, selector, routing) in [
        (DepthPlane::Depth, 0x12, 0, "vec4<f32>(d, 0.0, 0.0, 1.0)"),
        (DepthPlane::Depth, 0x13, 5, "vec4<f32>(d, d, d, 1.0)"),
        (DepthPlane::Depth, 0x15, 0, "vec4<f32>(s, d24, 0.0, 1.0)"),
        (DepthPlane::Depth, 0x15, 1, "vec4<f32>(d24, s, 0.0, 1.0)"),
        (DepthPlane::Stencil, 0x00, 6, "vec4<f32>(0.0, 0.0, 0.0, s)"),
    ] {
        let spec = DepthSampleSpec {
            plane,
            base_format: base,
            selector,
        };
        assert_eq!(depth_convert_routing(spec), routing);
        assert!(
            wgsl_to_spirv(&depth_convert_wgsl(spec)).is_ok(),
            "conversion for base {base:#x} selector {selector} translates"
        );
    }
}

#[test]
fn sampled_depth_lookup_and_invalidation_are_exact() {
    let format = vk::Format::D32_SFLOAT_S8_UINT;
    let key = depth_key(0x4000, 8, 4, format);
    let mut destroyed: Vec<u32> = Vec::new();
    let mut sampled: DepthStore<u32> = DepthStore::new();
    let mut pending: DepthStore<u32> = DepthStore::new();
    let mut committed: DepthStore<u32> = DepthStore::new();
    let mut retained = RetainedTargets::new();
    committed.record(key, 0x5000, 3, 256, &mut |p| destroyed.push(p));
    pending.stage(key, 0x5000, 2, 256, &mut |p| destroyed.push(p));
    sampled.stage(key, 0x5000, 1, 256, &mut |p| destroyed.push(p));
    // Newest first: the sampled surface, then the staged
    // store, then the committed one, by either plane.
    for plane in [DepthPlane::Depth, DepthPlane::Stencil] {
        let addr = if plane == DepthPlane::Depth {
            0x4000
        } else {
            0x5000
        };
        assert_eq!(
            depth_sample_lookup(&sampled, &pending, &committed, addr, 8, 4, plane)
                .map(|(source, _, payload)| (source, *payload)),
            Some((DepthSampleSource::Sampled, 1))
        );
    }
    // Another extent at the plane is another surface.
    assert_eq!(
        depth_sample_lookup(
            &sampled,
            &pending,
            &committed,
            0x4000,
            4,
            4,
            DepthPlane::Depth
        ),
        None
    );
    sampled.discard(&mut |p| destroyed.push(p));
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
        Some((DepthSampleSource::Pending, 2))
    );
    // A colour write over the stencil plane alone retires
    // every store's surface, so no older depth resurrects
    // behind the plane the colour replaced.
    colour_written(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        0x5000,
        32,
        None,
        None,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(
        depth_sample_lookup(
            &sampled,
            &pending,
            &committed,
            0x4000,
            8,
            4,
            DepthPlane::Depth
        ),
        None
    );
    // Keeping a surface for a sample does not retire the
    // committed hand-off at its address, and a later store
    // retires the sampled surface it supersedes.
    committed.record(key, 0x5000, 3, 256, &mut |p| destroyed.push(p));
    sampled.stage(key, 0x5000, 1, 256, &mut |p| destroyed.push(p));
    assert_eq!(committed.peek(&key), Some(&3));
    stage_depth(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        key,
        0x5000,
        4,
        256,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(sampled.peek(&key), None);
    assert_eq!(
        depth_sample_lookup(
            &sampled,
            &pending,
            &committed,
            0x5000,
            8,
            4,
            DepthPlane::Stencil
        )
        .map(|(source, _, payload)| (source, *payload)),
        Some((DepthSampleSource::Pending, 4))
    );
}

fn vertex_program() -> Vec<u8> {
    let (pa, o) = (Bank::PrimaryAttr, Bank::Output);
    let mv = |dest: u8, src: u8| {
        asm::mov(false, Dest::new(o, dest), [true; 4], Src::reg(pa, src)).expect("mov")
    };
    gxpwrite::write(
        &ProgramSpec::vertex(vec![mv(0, 0), mv(4, 4)])
            .with_parameters(vec![
                ParamSpec::attribute("IN.position", 0, 4),
                ParamSpec::attribute("IN.color", 4, 4),
            ])
            .with_default_uniform_regs(16)
            .with_containers(vec![
                ContainerSpec {
                    index: 14,
                    base_sa: 0,
                    size_regs: 16,
                },
                ContainerSpec {
                    index: 16,
                    base_sa: 16,
                    size_regs: 4,
                },
            ])
            .with_registers(8, 20, 8)
            .with_outputs(VertexOutputs {
                color0: false,
                texcoords: vec![(0, 4)],
            }),
    )
}

/// Colour is the destination plus the interpolated colour:
/// the output bank is read before it is written, so the
/// program declares the destination texture.
fn dest_fragment() -> Vec<u8> {
    let add = asm::alu(
        vitars_shader::ir::Op::Add,
        false,
        Dest::new(Bank::Temp, 0),
        [true; 4],
        Src::reg(Bank::Output, 0),
        Src::reg(Bank::PrimaryAttr, 0),
    )
    .expect("add");
    let pack = asm::pack(
        Dest::new(Bank::Output, 0),
        asm::PackFmt::U8,
        Bank::Temp,
        0,
        asm::PackFmt::F32,
        [0, 1, 2, 3],
        [true; 4],
        true,
    )
    .expect("pack");
    gxpwrite::write(
        &ProgramSpec::fragment(vec![add, pack])
            .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
            .with_default_uniform_regs(16)
            .with_containers(vec![
                ContainerSpec {
                    index: 14,
                    base_sa: 0,
                    size_regs: 16,
                },
                ContainerSpec {
                    index: 16,
                    base_sa: 16,
                    size_regs: 4,
                },
            ])
            .with_registers(4, 20, 8),
    )
}

fn colour_fragment() -> Vec<u8> {
    let pack = asm::pack(
        Dest::new(Bank::Output, 0),
        asm::PackFmt::U8,
        Bank::PrimaryAttr,
        0,
        asm::PackFmt::F32,
        [0, 1, 2, 3],
        [true; 4],
        true,
    )
    .expect("pack");
    gxpwrite::write(
        &ProgramSpec::fragment(vec![pack])
            .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
            .with_default_uniform_regs(16)
            .with_containers(vec![
                ContainerSpec {
                    index: 14,
                    base_sa: 0,
                    size_regs: 16,
                },
                ContainerSpec {
                    index: 16,
                    base_sa: 16,
                    size_regs: 4,
                },
            ])
            .with_registers(4, 20, 8),
    )
}

fn texture_fragment() -> Vec<u8> {
    sampler_fragment(2, false)
}

fn cube_fragment() -> Vec<u8> {
    sampler_fragment(3, true)
}

fn sampler_fragment(coords: u8, cube: bool) -> Vec<u8> {
    let sample =
        asm::tex(Dest::new(Bank::Temp, 0), 12, Bank::PrimaryAttr, 0, coords).expect("tex");
    let mut sampler = ParamSpec::sampler("tex0", 0);
    sampler.sampler_cube = cube;
    let pack = asm::pack(
        Dest::new(Bank::Output, 0),
        asm::PackFmt::U8,
        Bank::Temp,
        0,
        asm::PackFmt::F32,
        [0, 1, 2, 3],
        [true; 4],
        true,
    )
    .expect("pack");
    gxpwrite::write(
        &ProgramSpec::fragment(vec![sample, pack])
            .with_parameters(vec![sampler])
            .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
            .with_texture_control(vec![(4, 0)])
            .with_default_uniform_regs(16)
            .with_containers(vec![
                ContainerSpec {
                    index: 14,
                    base_sa: 0,
                    size_regs: 16,
                },
                ContainerSpec {
                    index: 16,
                    base_sa: 16,
                    size_regs: 4,
                },
                ContainerSpec {
                    index: 19,
                    base_sa: 20,
                    size_regs: 8,
                },
            ])
            .with_registers(4, 28, 8),
    )
}

/// A vertex program whose colour comes from a guest-memory
/// window: a 64-byte uniform buffer at GXM index 0, its pointer
/// in DATA slot 0 (`sa[20]`), loaded as one vec4 burst.
fn mem_vertex_program() -> Vec<u8> {
    use vitars_shader::usse::asm::IntSrc;
    let (pa, o, t) = (Bank::PrimaryAttr, Bank::Output, Bank::Temp);
    gxpwrite::write(
        &ProgramSpec::vertex(vec![
            asm::ldmem(
                Dest::new(t, 0),
                4,
                (Bank::SecondaryAttr, 20),
                IntSrc::Imm(0),
                IntSrc::Imm(0),
            )
            .expect("ldmem"),
            asm::mov(false, Dest::new(o, 0), [true; 4], Src::reg(pa, 0)).expect("mov"),
            asm::mov(false, Dest::new(o, 4), [true; 4], Src::reg(t, 0)).expect("mov"),
        ])
        .with_parameters(vec![
            ParamSpec::attribute("IN.position", 0, 4),
            ParamSpec::attribute("IN.color", 4, 4),
            ParamSpec::uniform_buffer("g_Colour", 0, 64),
        ])
        .with_ub_bindings(vec![(0, 0)])
        .with_default_uniform_regs(16)
        .with_containers(vec![
            ContainerSpec {
                index: 14,
                base_sa: 0,
                size_regs: 16,
            },
            ContainerSpec {
                index: 16,
                base_sa: 16,
                size_regs: 4,
            },
            ContainerSpec {
                index: 19,
                base_sa: 20,
                size_regs: 4,
            },
        ])
        .with_registers(8, 24, 8)
        .with_outputs(VertexOutputs {
            color0: false,
            texcoords: vec![(0, 4)],
        }),
    )
}

/// The fragment mirror: colour loaded from its own window.
fn mem_fragment_program() -> Vec<u8> {
    use vitars_shader::usse::asm::IntSrc;
    let t = Bank::Temp;
    let pack = asm::pack(
        Dest::new(Bank::Output, 0),
        asm::PackFmt::U8,
        t,
        0,
        asm::PackFmt::F32,
        [0, 1, 2, 3],
        [true; 4],
        true,
    )
    .expect("pack");
    gxpwrite::write(
        &ProgramSpec::fragment(vec![
            asm::ldmem(
                Dest::new(t, 0),
                4,
                (Bank::SecondaryAttr, 20),
                IntSrc::Imm(0),
                IntSrc::Imm(0),
            )
            .expect("ldmem"),
            pack,
        ])
        .with_parameters(vec![ParamSpec::uniform_buffer("g_Colour", 0, 64)])
        .with_ub_bindings(vec![(0, 0)])
        .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
        .with_default_uniform_regs(16)
        .with_containers(vec![
            ContainerSpec {
                index: 14,
                base_sa: 0,
                size_regs: 16,
            },
            ContainerSpec {
                index: 16,
                base_sa: 16,
                size_regs: 4,
            },
            ContainerSpec {
                index: 19,
                base_sa: 20,
                size_regs: 4,
            },
        ])
        .with_registers(4, 24, 8),
    )
}

/// A vertex program sampling unit 0 at the colour attribute's
/// xy, forwarding the texel as the varying colour.
fn sampler_vertex_program() -> Vec<u8> {
    let (pa, o, t) = (Bank::PrimaryAttr, Bank::Output, Bank::Temp);
    gxpwrite::write(
        &ProgramSpec::vertex(vec![
            asm::tex(Dest::new(t, 0), 12, pa, 4, 2).expect("tex"),
            asm::mov(false, Dest::new(o, 0), [true; 4], Src::reg(pa, 0)).expect("mov"),
            asm::mov(false, Dest::new(o, 4), [true; 4], Src::reg(t, 0)).expect("mov"),
        ])
        .with_parameters(vec![
            ParamSpec::attribute("IN.position", 0, 4),
            ParamSpec::attribute("IN.color", 4, 4),
            ParamSpec::sampler("tex0", 0),
        ])
        .with_texture_control(vec![(4, 0)])
        .with_default_uniform_regs(16)
        .with_containers(vec![
            ContainerSpec {
                index: 14,
                base_sa: 0,
                size_regs: 16,
            },
            ContainerSpec {
                index: 16,
                base_sa: 16,
                size_regs: 4,
            },
            ContainerSpec {
                index: 19,
                base_sa: 20,
                size_regs: 8,
            },
        ])
        .with_registers(8, 28, 8)
        .with_outputs(VertexOutputs {
            color0: false,
            texcoords: vec![(0, 4)],
        }),
    )
}

fn uniform_pair() -> (Vec<u8>, Vec<u8>) {
    let vertex = gxpwrite::write(
        &ProgramSpec::vertex(vec![
            asm::mov(
                false,
                Dest::new(Bank::Output, 0),
                [true; 4],
                Src::reg(Bank::PrimaryAttr, 0),
            )
            .expect("mov"),
            asm::mov(
                false,
                Dest::new(Bank::Output, 4),
                [true; 4],
                Src::reg(Bank::SecondaryAttr, 16),
            )
            .expect("mov"),
        ])
        .with_parameters(vec![
            ParamSpec::attribute("IN.position", 0, 4),
            ParamSpec::uniform("u_colour", 16, 4),
        ])
        .with_default_uniform_regs(32)
        .with_containers(vec![
            ContainerSpec {
                index: 14,
                base_sa: 0,
                size_regs: 32,
            },
            ContainerSpec {
                index: 16,
                base_sa: 32,
                size_regs: 4,
            },
        ])
        .with_registers(4, 36, 8)
        .with_outputs(VertexOutputs {
            color0: false,
            texcoords: vec![(0, 4)],
        }),
    );
    let pack = asm::pack(
        Dest::new(Bank::Output, 0),
        asm::PackFmt::U8,
        Bank::SecondaryAttr,
        16,
        asm::PackFmt::F32,
        [0, 1, 2, 3],
        [true; 4],
        true,
    )
    .expect("pack");
    let fragment = gxpwrite::write(
        &ProgramSpec::fragment(vec![pack])
            .with_parameters(vec![ParamSpec::uniform("u_colour", 16, 4)])
            .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
            .with_default_uniform_regs(32)
            .with_containers(vec![
                ContainerSpec {
                    index: 14,
                    base_sa: 0,
                    size_regs: 32,
                },
                ContainerSpec {
                    index: 16,
                    base_sa: 32,
                    size_regs: 4,
                },
            ])
            .with_registers(4, 36, 8),
    );
    (vertex, fragment)
}

fn vertices(colour: [f32; 4]) -> Vec<u8> {
    vertices_at(
        [
            [-1.0, -1.0, 0.0, 1.0],
            [3.0, -1.0, 0.0, 1.0],
            [-1.0, 3.0, 0.0, 1.0],
        ],
        colour,
    )
}

fn vertices_at<const N: usize>(positions: [[f32; 4]; N], colour: [f32; 4]) -> Vec<u8> {
    let mut out = Vec::new();
    for position in positions {
        for value in position.into_iter().chain(colour) {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    out
}

fn textured_draw(addr_mode: u32, uv_left: f32, uv_right: f32) -> GxmDraw {
    let mut textured = draw([0.0; 4]);
    let gxp = textured.gxp.as_mut().expect("gxp");
    gxp.fprog = texture_fragment().into();
    let corners: [([f32; 4], [f32; 4]); 4] = [
        ([-1.0, -1.0, 0.0, 1.0], [uv_left, 0.5, 0.0, 1.0]),
        ([1.0, -1.0, 0.0, 1.0], [uv_right, 0.5, 0.0, 1.0]),
        ([1.0, 1.0, 0.0, 1.0], [uv_right, 0.5, 0.0, 1.0]),
        ([-1.0, 1.0, 0.0, 1.0], [uv_left, 0.5, 0.0, 1.0]),
    ];
    let mut bytes = Vec::new();
    for (position, uv) in corners {
        for value in position.into_iter().chain(uv) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    gxp.vertices = bytes.into();
    gxp.indices = [0u32, 1, 2, 0, 2, 3]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect::<Vec<_>>()
        .into();
    gxp.index_count = 6;
    gxp.textures = Arc::from([GxpTex {
        unit: 0,
        lod_bias: 0.0,
        tex: GxmTexture {
            key: 0x5eed,
            data_addr: 0x2000,
            width: 2,
            height: 1,
            faces: 1,
            rgba: Texels::ready(vec![255, 0, 0, 255, 0, 255, 0, 255]),
            texel: TexelSeam::Rgba8,
            base_format: 0,
            swizzle: 0,
            guest_bytes_unwritten: false,
            row_bytes: 8,
            min_filter_linear: false,
            mag_filter_linear: false,
            addr_mode_u: addr_mode,
            addr_mode_v: 2,
            lod_min: 0,
            gamma: false,
            levels: 1,
            mip_filter: 0,
            compressed: None,
            raw: None,
            planar_yuv: None,
        },
    }]);
    textured
}

/// A fullscreen quad sampling a cube map along `direction`,
/// every face a solid colour in +X, -X, +Y, -Y, +Z, -Z
/// order.
fn cube_draw(direction: [f32; 3]) -> GxmDraw {
    let mut textured = textured_draw(2, 0.0, 0.0);
    let gxp = textured.gxp.as_mut().expect("gxp");
    gxp.fprog = cube_fragment().into();
    let corners: [[f32; 4]; 4] = [
        [-1.0, -1.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0, 1.0],
    ];
    let mut bytes = Vec::new();
    for position in corners {
        for value in position
            .into_iter()
            .chain([direction[0], direction[1], direction[2], 1.0])
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    gxp.vertices = bytes.into();
    let faces: [[u8; 4]; 6] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [0, 255, 255, 255],
        [255, 0, 255, 255],
    ];
    let tex = &mut Arc::make_mut(&mut gxp.textures)[0].tex;
    tex.width = 2;
    tex.height = 2;
    tex.faces = 6;
    tex.row_bytes = 8;
    tex.rgba = Texels::ready(faces.into_iter().flat_map(|face| face.repeat(4)).collect());
    textured
}

fn draw(colour: [f32; 4]) -> GxmDraw {
    let stencil = [
        7 << 25,
        0,
        0,
        0,
        0xff,
        0xff,
        0,
        7 << 25,
        0,
        0,
        0,
        0xff,
        0xff,
        0,
    ];
    GxmDraw {
        space: DrawSpace::Ndc,
        vertices: Vec::new(),
        indices: Vec::new(),
        index_count: 0,
        texture: None,
        material: GxmMaterial::default(),
        opaque: true,
        exposure: 1.0,
        gxp: Some(GxpRecompile {
            vprog: vertex_program().into(),
            fprog: colour_fragment().into(),
            fprog_patched_vprog: Arc::from([]),
            vert_sa: vec![0u8; 128].into(),
            frag_sa: vec![0u8; 128].into(),
            frag_sa_addr: 0,
            mem_windows: Vec::new(),
            frag_mem_windows: Vec::new(),
            frag_store_windows: Vec::new(),
            vertices: vertices(colour).into(),
            vertex_stride: 32,
            attributes: Arc::from([
                GxpAttr {
                    reg_index: 0,
                    offset: 0,
                    gxm_format: 9,
                    components: 4,
                },
                GxpAttr {
                    reg_index: 4,
                    offset: 16,
                    gxm_format: 9,
                    components: 4,
                },
            ]),
            indices: [0u32, 1, 2]
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<_>>()
                .into(),
            index_count: 3,
            index_u32: true,
            primitive: 0,
            textures: Arc::from([]),
            vertex_textures: Arc::from([]),
            depth_write: true,
            depth_func: 3 << 22,
            depth_bias: (0, 0),
            cull_mode: 0,
            fragment_program_enabled: true,
            fprog_header: 0,
            blend: false,
            blend_state: [15, 0, 0, 0, 0, 0, 0],
            viewport: [4.0, 4.0, 2.0, -2.0, 0.5, 0.5],
            viewport_enable: 0,
            stencil,
            two_sided: false,
        }),
        shader_only: true,
        region_clip: RegionClip {
            mode: RegionClip::NONE,
            rect: [0; 4],
        },
        viewport: [4.0, 4.0, 2.0, -2.0, 0.5, 0.5],
        viewport_enable: 0,
        stencil,
        two_sided: false,
    }
}

fn scene(draws: Vec<GxmDraw>) -> RenderScene {
    RenderScene {
        draws,
        target: Some(RttTarget {
            data_addr: 0x1000,
            width: 8,
            height: 4,
            format: 0,
            gamma: false,
            msaa_downscale: false,
            multisample: 0,
            stride_px: 8,
        }),
        depth_clear: 1.0,
        ..RenderScene::default()
    }
}

fn drawn(outcome: GxmSceneOutcome) -> Vec<u8> {
    match outcome {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(reason) => panic!("scene refused: {}", reason.as_str()),
    }
}

fn chain_drawn(outcome: GxmChainOutcome) -> Vec<GxmChainTarget> {
    match outcome {
        GxmChainOutcome::Drawn(targets) => targets,
        GxmChainOutcome::Ineligible(reason) => {
            panic!("chain refused: {}", reason.as_str())
        }
    }
}

fn texel(pixels: &[u8], x: usize, y: usize) -> [u8; 4] {
    let at = (y * 8 + x) * 4;
    pixels[at..at + 4].try_into().expect("texel")
}

/// The real loader, where the host has one: authored guest shader
/// pairs draw through Vulkan pipelines, with depth, blend, cull,
/// stencil, viewport, region clip, texture and SA uniforms each
/// deciding a readback. Hosts without Vulkan skip.
#[test]
fn the_host_draws_guest_scenes_on_vulkan_pipelines() {
    let device = match Device::open() {
        Ok(device) => device,
        Err(VulkanError::LoaderUnavailable(why)) => {
            eprintln!("no usable Vulkan on this host - skipping: {why}");
            return;
        }
        Err(VulkanError::NoGraphicsDevice) => {
            eprintln!("Vulkan present but no graphics device - skipping");
            return;
        }
        Err(other) => panic!("Vulkan device open failed: {other}"),
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // A solid guest-shader triangle, then the same scene again:
    // the pipeline cache must not grow.
    let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &red, clear)
            .expect("red scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    assert_eq!(renderer.cached_pipelines(), 1);
    // The eight-byte kinds read back whole: a float target's
    // halves and a raw64 target's register words, at eight
    // bytes a texel, never the four-byte truncation.
    let mut float = scene(vec![draw([1.0, 0.5, 0.25, 1.0])]);
    float.target.as_mut().expect("target").format = 0x4100_0000;
    match renderer
        .draw_scene(&device, &float, clear)
        .expect("float scene")
    {
        GxmSceneOutcome::Drawn(pixels) => {
            assert_eq!(pixels.len(), 8 * 4 * 8);
            let halves: Vec<u8> = [0x3c00u16, 0x3800, 0x3400, 0x3c00]
                .iter()
                .flat_map(|half| half.to_le_bytes())
                .collect();
            assert!(pixels.chunks_exact(8).all(|t| t == halves));
        }
        GxmSceneOutcome::Ineligible(reason) => {
            eprintln!("device cannot draw the float target ({}) - skipping", reason.as_str());
        }
    }
    let mut raw = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    raw.target.as_mut().expect("target").format = 0x1100_0000;
    match renderer.draw_scene(&device, &raw, clear).expect("raw scene") {
        GxmSceneOutcome::Drawn(pixels) => {
            assert_eq!(pixels.len(), 8 * 4 * 8);
            assert!(pixels.chunks_exact(8).all(|t| t == &pixels[..8]));
        }
        GxmSceneOutcome::Ineligible(reason) => {
            eprintln!("device cannot draw the raw64 target ({}) - skipping", reason.as_str());
        }
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &red, clear)
            .expect("red scene again"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    assert_eq!(renderer.cached_pipelines(), 1);

    // Blend over the first draw at equal depth.
    let mut blended = draw([0.0, 1.0, 0.0, 0.5]);
    blended.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 4, 5];
    let pixels = drawn(
        renderer
            .draw_scene(
                &device,
                &scene(vec![draw([1.0, 0.0, 0.0, 1.0]), blended]),
                clear,
            )
            .expect("blend scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [128, 128, 0, 191]);

    // Cull: this winding is kept by guest CW and discarded by CCW.
    let mut cw = draw([1.0, 0.0, 0.0, 1.0]);
    cw.gxp.as_mut().expect("gxp").cull_mode = 1;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![cw]), clear)
            .expect("cw scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    let mut ccw = draw([1.0, 0.0, 0.0, 1.0]);
    ccw.gxp.as_mut().expect("gxp").cull_mode = 2;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![ccw]), clear)
            .expect("ccw scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 0, 0, 255]);

    // Stencil: a masked-off NEVER draw replaces the reference,
    // then an EQUAL draw paints only where it landed.
    let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = mark.gxp.as_mut().expect("gxp");
        gxp.blend_state[0] = 0;
        gxp.depth_write = false;
        gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 1, 0, 2, 0, 0, 0xff, 0xff, 1];
    }
    let mut paint = draw([0.0, 1.0, 0.0, 1.0]);
    paint.gxp.as_mut().expect("gxp").stencil = [
        2 << 25,
        0,
        0,
        0,
        0xff,
        0xff,
        1,
        2 << 25,
        0,
        0,
        0,
        0xff,
        0xff,
        1,
    ];
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![mark, paint]), clear)
            .expect("stencil scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);

    // Viewport half width, then a region clip inside it.
    let mut half = draw([1.0, 0.0, 0.0, 1.0]);
    half.gxp.as_mut().expect("gxp").viewport = [2.0, 2.0, 2.0, -2.0, 0.5, 0.5];
    half.viewport = half.gxp.as_ref().expect("gxp").viewport;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![half]), clear)
            .expect("half scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 7, 0), [0, 0, 0, 255]);
    let mut clipped = draw([1.0, 0.0, 0.0, 1.0]);
    clipped.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 1, 3],
    };
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![clipped]), clear)
            .expect("clipped scene"),
    );
    assert_eq!(texel(&pixels, 1, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 2, 0), [0, 0, 0, 255]);

    // SA uniforms: the fragment packs its SA colour.
    let (vprog, fprog) = uniform_pair();
    let mut uniform = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = uniform.gxp.as_mut().expect("gxp");
        gxp.vprog = vprog.into();
        gxp.fprog = fprog.into();
        let mut sa = vec![0u8; 128];
        for (i, value) in [0.0f32, 1.0, 0.0, 1.0].into_iter().enumerate() {
            sa[64 + i * 4..68 + i * 4].copy_from_slice(&value.to_le_bytes());
        }
        gxp.vert_sa = sa.clone().into();
        gxp.frag_sa = sa.into();
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![uniform]), clear)
            .expect("uniform scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);

    // A textured quad: left texel red, right texel green. The same
    // quad stretched past both edges separates repeat, clamp and
    // mirror address modes.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![textured_draw(2, 0.25, 0.75)]), clear)
            .expect("textured scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 7, 0), [0, 255, 0, 255]);
    for (addr_mode, left, right) in [
        (0, [255, 0, 0, 255], [0, 255, 0, 255]),
        (2, [255, 0, 0, 255], [0, 255, 0, 255]),
        (1, [0, 255, 0, 255], [255, 0, 0, 255]),
    ] {
        let pixels = drawn(
            renderer
                .draw_scene(
                    &device,
                    &scene(vec![textured_draw(addr_mode, -0.75, 1.75)]),
                    clear,
                )
                .expect("address mode scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), left, "addr mode {addr_mode} left");
        assert_eq!(texel(&pixels, 7, 0), right, "addr mode {addr_mode} right");
    }

    // A minified mip-filtered texture samples the generated chain:
    // red, black, black, green in one pixel averages to a quarter
    // of each end colour, where the base level alone is black.
    let mut mip = textured_draw(2, 0.0, 1.0);
    {
        let gxp = mip.gxp.as_mut().expect("gxp");
        gxp.viewport = [0.5, 0.5, 0.5, -0.5, 0.5, 0.5];
        let tex = &mut Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.width = 4;
        tex.rgba = Texels::ready(vec![
            255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 255, 0, 255,
        ]);
        tex.min_filter_linear = true;
        tex.levels = 3;
        tex.mip_filter = 1;
    }
    mip.viewport = mip.gxp.as_ref().expect("gxp").viewport;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![mip]), clear)
            .expect("mip scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [64, 64, 0, 255]);

    // Orientation: a guest triangle in the top-left NDC quadrant
    // lands top-left under the ordinary negative yScale and
    // bottom-left when yScale is positive.
    let quadrant = [
        [-1.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0, 1.0],
    ];
    let mut upright = draw([1.0, 0.0, 0.0, 1.0]);
    upright.gxp.as_mut().expect("gxp").vertices =
        vertices_at(quadrant, [1.0, 0.0, 0.0, 1.0]).into();
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![upright]), clear)
            .expect("upright scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 0, 3), [0, 0, 0, 255]);
    let mut flipped = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = flipped.gxp.as_mut().expect("gxp");
        gxp.vertices = vertices_at(quadrant, [1.0, 0.0, 0.0, 1.0]).into();
        gxp.viewport = [4.0, 4.0, 2.0, 2.0, 0.5, 0.5];
    }
    flipped.viewport = flipped.gxp.as_ref().expect("gxp").viewport;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![flipped]), clear)
            .expect("positive yScale scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 0, 0, 255]);
    assert_eq!(texel(&pixels, 0, 3), [255, 0, 0, 255]);

    // A disabled viewport means window pixels, y down.
    let mut window = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = window.gxp.as_mut().expect("gxp");
        gxp.vertices = vertices_at(
            [
                [0.0, 0.0, 0.0, 1.0],
                [8.0, 0.0, 0.0, 1.0],
                [0.0, 4.0, 0.0, 1.0],
            ],
            [1.0, 0.0, 0.0, 1.0],
        )
        .into();
        gxp.viewport_enable = SCE_GXM_VIEWPORT_DISABLED;
    }
    window.viewport_enable = SCE_GXM_VIEWPORT_DISABLED;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![window]), clear)
            .expect("window pixel scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 7, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 7, 3), [0, 0, 0, 255]);

    // Depth order both ways, and the colour mask's alpha-low-bit
    // order.
    let far = |colour: [f32; 4], z: f32| {
        let mut d = draw(colour);
        d.gxp.as_mut().expect("gxp").vertices = vertices_at(
            [
                [-1.0, -1.0, z, 1.0],
                [3.0, -1.0, z, 1.0],
                [-1.0, 3.0, z, 1.0],
            ],
            colour,
        )
        .into();
        d
    };
    let pixels = drawn(
        renderer
            .draw_scene(
                &device,
                &scene(vec![
                    far([1.0, 0.0, 0.0, 1.0], 1.0),
                    far([0.0, 1.0, 0.0, 1.0], -1.0),
                ]),
                clear,
            )
            .expect("near over far scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);
    let pixels = drawn(
        renderer
            .draw_scene(
                &device,
                &scene(vec![
                    far([0.0, 1.0, 0.0, 1.0], -1.0),
                    far([1.0, 0.0, 0.0, 1.0], 1.0),
                ]),
                clear,
            )
            .expect("far behind near scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);
    let mut masked = draw([1.0, 1.0, 1.0, 0.0]);
    masked.gxp.as_mut().expect("gxp").blend_state[0] = 0x2;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![masked]), [0.0, 0.0, 0.0, 1.0])
            .expect("colour mask scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);

    // The reversed winding swaps which cull mode keeps the draw.
    for (cull_mode, want) in [(1, [0, 0, 0, 255]), (2, [255, 0, 0, 255])] {
        let mut reversed = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = reversed.gxp.as_mut().expect("gxp");
            gxp.cull_mode = cull_mode;
            gxp.indices = [0u32, 2, 1]
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<_>>()
                .into();
        }
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![reversed]), clear)
                .expect("reversed winding scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), want, "cull mode {cull_mode}");
    }

    // An empty scene is exactly its clear.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![]), [1.0, 0.0, 0.0, 1.0])
            .expect("empty scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));

    // A gamma target draws through its sRGB attachment.
    let mut gamma = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    gamma.target.as_mut().expect("target").gamma = true;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &gamma, clear)
            .expect("gamma scene"));
    assert!(pixels.chunks_exact(4).all(|t| t == [255,
        0, 0, 255])
    );
    // Whole-scene refusals name their reason and draw nothing.
    let mut primitive = draw([1.0, 0.0, 0.0, 1.0]);
    primitive.gxp.as_mut().expect("gxp").primitive = 0x0400_0000;
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![primitive]), clear)
            .expect("primitive scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::Primitive)
    );
    let mut blend = draw([1.0, 0.0, 0.0, 1.0]);
    blend.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 11, 5, 4, 5];
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![blend]), clear)
            .expect("blend scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::BlendState)
    );
    let mut index = draw([1.0, 0.0, 0.0, 1.0]);
    index.gxp.as_mut().expect("gxp").indices = [0u32, 1, 9]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect::<Vec<_>>()
        .into();
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![index]), clear)
            .expect("index scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::Index)
    );
    let mut no_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    no_target.target = None;
    assert_eq!(
        renderer
            .draw_scene(&device, &no_target, clear)
            .expect("no target scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::NoTarget)
    );
    let mut msaa = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    msaa.target.as_mut().expect("target").multisample = 2;
    assert_eq!(
        renderer
            .draw_scene(&device, &msaa, clear)
            .expect("msaa scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa)
    );
    // A FORCE_LOAD naming no depth surface loads nothing and
    // starts cleared, as on the wgpu chain; it is not refused.
    let mut depth_load = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    depth_load.zls_control = 0x2;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &depth_load, clear)
            .expect("depth load scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    let mut without_gxp = draw([1.0, 0.0, 0.0, 1.0]);
    without_gxp.gxp = None;
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![without_gxp]), clear)
            .expect("draw without gxp scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::DrawWithoutGxp)
    );
    // A zero-scale viewport is degenerate, never fullscreen.
    let mut zero_viewport = draw([1.0, 0.0, 0.0, 1.0]);
    zero_viewport.gxp.as_mut().expect("gxp").viewport = [4.0, 0.0, 2.0, -2.0, 0.5, 0.5];
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![zero_viewport]), clear)
            .expect("zero viewport scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::Viewport)
    );
    // Border address modes take the wgpu chain's spelling
    // (clamp) and draw; past the guest's eight modes refuses.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![textured_draw(5, -1.25, 1.75)]), clear)
            .expect("border sampler scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![textured_draw(8, 0.25, 0.75)]), clear)
            .expect("unknown sampler scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::SamplerState)
    );
    // A zero-index draw contributes nothing and is skipped, and a
    // scene whose draws all skip is exactly its clear even over a
    // gamma target.
    let mut zero_index = draw([1.0, 0.0, 0.0, 1.0]);
    zero_index.index_count = 0;
    zero_index.gxp.as_mut().expect("gxp").index_count = 0;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![zero_index]), [0.0, 1.0, 0.0, 1.0])
            .expect("zero index scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 255, 0, 255]));
    let mut clipped = draw([1.0, 0.0, 0.0, 1.0]);
    clipped.region_clip = RegionClip {
        mode: 0x4000_0000,
        rect: [0, 0, 0, 0],
    };
    let mut gamma_clipped = scene(vec![clipped]);
    gamma_clipped.target.as_mut().expect("target").gamma = true;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &gamma_clipped, [0.0, 0.0, 1.0, 1.0])
            .expect("all clipped scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));

    // A chain: the first pass paints its target red, the second
    // samples that target by address - its guest bytes are stale
    // black, so red out proves the substitution.
    let mut composite = textured_draw(2, 0.25, 0.75);
    {
        let tex = &mut Arc::make_mut(&mut composite.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
        tex.guest_bytes_unwritten = true;
    }
    let mut display = scene(vec![composite]);
    display.target.as_mut().expect("target").data_addr = 0x3000;
    match renderer
        .draw_chain(&device, &[red.clone(), display], clear, 0)
        .expect("chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert_eq!(targets.len(), 2);
            assert_eq!(targets[0].data_addr, 0x1000);
            assert_eq!(targets[1].data_addr, 0x3000);
            assert!(
                targets[1]
                    .rgba
                    .chunks_exact(4)
                    .all(|t| t == [255, 0, 0, 255]),
                "composite sampled the rendered target, not stale bytes"
            );
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("chain refused: {}", reason.as_str())
        }
    }
    // Composition: a second pass into the same target loads the
    // first pass's image. Its clipped green strip paints over
    // the red, the rest stays red rather than clearing, and a
    // strict LESS depth test at the first pass's own depth
    // still paints because depth clears per scene. A third
    // pass sampling the composed target sees both colours.
    let mut strip = draw([0.0, 1.0, 0.0, 1.0]);
    strip.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 1, 3],
    };
    strip.gxp.as_mut().expect("gxp").depth_func = 1 << 22;
    // A textured strip beside it, so the composition seed is
    // staged after texture bytes rather than at offset zero:
    // a seed copied from the wrong offset would load this
    // blue staging over the red the strip leaves alone.
    let mut blue = textured_draw(2, 0.0, 1.0);
    blue.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [2, 0, 3, 3],
    };
    {
        let tex = &mut Arc::make_mut(&mut blue.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.width = 8;
        tex.height = 4;
        tex.rgba = Texels::ready([0, 0, 255, 255].repeat(32));
        tex.row_bytes = 32;
    }
    let mut sample_composed = textured_draw(2, 0.0, 1.0);
    {
        let tex =
            &mut Arc::make_mut(&mut sample_composed.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
        tex.guest_bytes_unwritten = true;
    }
    let mut display = scene(vec![sample_composed]);
    display.target.as_mut().expect("target").data_addr = 0x3000;
    match renderer
        .draw_chain(
            &device,
            &[red.clone(), scene(vec![strip, blue]), display],
            clear,
            0,
        )
        .expect("same target chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert_eq!(targets.len(), 3);
            assert_eq!(targets[1].data_addr, 0x1000);
            assert!(targets[0].rgba.is_empty() && targets[1].rgba.is_empty());
            assert_eq!(texel(&targets[2].rgba, 0, 0), [0, 255, 0, 255]);
            assert_eq!(texel(&targets[2].rgba, 2, 0), [0, 0, 255, 255]);
            assert_eq!(texel(&targets[2].rgba, 7, 0), [255, 0, 0, 255]);
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("same target chain refused: {}", reason.as_str())
        }
    }

    // Composition into the presented target itself: its first
    // pass clears to the frame clear, not transparent black,
    // so where neither strip paints the backdrop stands.
    let mut green_strip = draw([0.0, 1.0, 0.0, 1.0]);
    green_strip.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 1, 3],
    };
    let mut red_strip = draw([1.0, 0.0, 0.0, 1.0]);
    red_strip.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [2, 0, 3, 3],
    };
    match renderer
        .draw_chain(
            &device,
            &[scene(vec![green_strip]), scene(vec![red_strip])],
            [0.0, 0.0, 1.0, 1.0],
            0,
        )
        .expect("composed final target")
    {
        GxmChainOutcome::Drawn(targets) => {
            let last = targets.last().expect("targets");
            assert_eq!(texel(&last.rgba, 0, 0), [0, 255, 0, 255]);
            assert_eq!(texel(&last.rgba, 2, 0), [255, 0, 0, 255]);
            assert_eq!(texel(&last.rgba, 7, 0), [0, 0, 255, 255]);
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("composed final target refused: {}", reason.as_str())
        }
    }

    // A refusal draws nothing and leaves the renderer usable.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &red, clear)
            .expect("red scene after refusals"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));

    // Depth-stencil retention, on a fresh renderer so no
    // earlier retained surface answers. A near red pass
    // FORCE_STOREs its depth; a far green pass into another
    // target FORCE_LOADs it under a strict LESS test, so the
    // green is occluded whole and the blue clear stands -
    // where a cleared depth would let it paint.
    let mut renderer = GxmSceneRenderer::new(&device);
    let blue = [0.0, 0.0, 1.0, 1.0];
    let mut store_scene = scene(vec![far([1.0, 0.0, 0.0, 1.0], -1.0)]);
    store_scene.depth_addr = 0x8000;
    store_scene.zls_control = 0x4;
    let load_scene = |target: u32, depth: u32| {
        let mut green = far([0.0, 1.0, 0.0, 1.0], 1.0);
        green.gxp.as_mut().expect("gxp").depth_func = 1 << 22;
        let mut load = scene(vec![green]);
        load.target.as_mut().expect("target").data_addr = target;
        load.depth_addr = depth;
        load.zls_control = 0x2;
        load
    };
    // Within one chain the staged store is already visible
    // to the load pass behind it.
    match renderer
        .draw_chain(
            &device,
            &[store_scene.clone(), load_scene(0x3000, 0x8000)],
            blue,
            0,
        )
        .expect("depth hand-off chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert!(
                targets[0]
                    .rgba
                    .chunks_exact(4)
                    .all(|t| t == [255, 0, 0, 255])
            );
            assert!(
                targets[1]
                    .rgba
                    .chunks_exact(4)
                    .all(|t| t == [0, 0, 255, 255]),
                "far pass occluded by the depth stored earlier in the chain"
            );
        }
        GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
            eprintln!("depth format cannot transfer on this host - skipping");
            return;
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("depth hand-off chain refused: {}", reason.as_str())
        }
    }
    // Across frames the committed store still occludes.
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x3000, 0x8000)], blue, 0)
            .expect("depth load next frame"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 0, 255, 255]),
        "far pass occluded by the depth retained across frames"
    );
    // A load with nothing retained starts cleared and paints.
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x3000, 0x9000)], blue, 0)
            .expect("depth load with nothing saved"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255])
    );
    // A single scene commits its own store for the next.
    let mut single_store = store_scene.clone();
    single_store.depth_addr = 0x9000;
    drawn(
        renderer
            .draw_scene(&device, &single_store, clear)
            .expect("single store scene"),
    );
    let pixels = drawn(
        renderer
            .draw_scene(&device, &load_scene(0x3000, 0x9000), blue)
            .expect("single load scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));
    // A split load surface loads from the stored address and
    // stores to its own, which the next load then reads.
    let mut split = load_scene(0x5000, 0xa000);
    split.depth_load_addr = 0x8000;
    split.zls_control = 0x2 | 0x4;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[split], blue, 0)
            .expect("split depth load"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 0, 255, 255]),
        "split load occluded by the depth at its load address"
    );
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x5000, 0xa000)], blue, 0)
            .expect("load of the split store"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 0, 255, 255])
    );
    // A refused chain naming the depth surface invalidates
    // the retained depth: the next load starts cleared.
    let mut refused = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    refused.target.as_mut().expect("target").data_addr = 0x3000;
    refused.draws[0].gxp.as_mut().expect("gxp").primitive = 0x0400_0000;
    refused.depth_addr = 0x8000;
    assert_eq!(
        renderer
            .draw_chain(&device, &[refused], blue, 0)
            .expect("refused chain"),
        GxmChainOutcome::Ineligible(IneligibleReason::Primitive)
    );
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x3000, 0x8000)], blue, 0)
            .expect("depth load after invalidation"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255]),
        "invalidated depth no longer occludes"
    );
    // A store staged in a chain that later refuses is
    // discarded, never committed.
    let mut staged_store = store_scene.clone();
    staged_store.depth_addr = 0xc000;
    let mut refused = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    refused.target.as_mut().expect("target").data_addr = 0x3000;
    refused.draws[0].gxp.as_mut().expect("gxp").primitive = 0x0400_0000;
    assert_eq!(
        renderer
            .draw_chain(&device, &[staged_store, refused], blue, 0)
            .expect("chain refusing after a store"),
        GxmChainOutcome::Ineligible(IneligibleReason::Primitive)
    );
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x6000, 0xc000)], blue, 0)
            .expect("load after discarded store"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255]),
        "discarded pending store does not occlude"
    );

    // Depth sampling: a near strip leaves depth 0 on the
    // left half and the clear's 1 on the right, and a later
    // pass binding that plane as an F32 texture reads the
    // values back as colour - black where near, red where
    // cleared. The writer never FORCE_STOREs in the first
    // chain, so the surface is kept for the sample alone
    // and a reader alone next frame refuses; a FORCE_STORE
    // writer then makes the same reader draw across frames.
    'sampling: {
        let plane_reader = |addr: u32, base: u32, selector: u32, row: u32| {
            let mut bound = textured_draw(2, 0.0, 1.0);
            let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
            tex.data_addr = addr;
            tex.width = 8;
            tex.height = 4;
            tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
            tex.guest_bytes_unwritten = true;
            tex.base_format = base;
            tex.swizzle = selector << 12;
            tex.row_bytes = row;
            let mut reader = scene(vec![bound]);
            reader.target.as_mut().expect("target").data_addr = 0x3000;
            reader
        };
        let depth_writer = |zls: u32| {
            let mut strip = far([1.0, 0.0, 0.0, 1.0], -1.0);
            strip.region_clip = RegionClip {
                mode: RegionClip::INSIDE,
                rect: [0, 0, 3, 3],
            };
            let mut writer = scene(vec![strip]);
            writer.depth_addr = 0x4000;
            writer.stencil_addr = 0x5000;
            writer.zls_control = zls;
            writer
        };
        let sampled = |targets: &[GxmChainTarget]| {
            assert_eq!(texel(&targets[0].rgba, 0, 0), [0, 0, 0, 255]);
            assert_eq!(texel(&targets[0].rgba, 7, 0), [255, 0, 0, 255]);
        };
        match renderer
            .draw_chain(
                &device,
                &[depth_writer(0), plane_reader(0x4000, 0x12, 0, 32)],
                clear,
                0,
            )
            .expect("depth sampling chain")
        {
            GxmChainOutcome::Drawn(targets) => sampled(&targets[1..]),
            GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
                eprintln!("depth format cannot be sampled on this host - skipping");
                break 'sampling;
            }
            GxmChainOutcome::Ineligible(reason) => {
                panic!("depth sampling chain refused: {}", reason.as_str())
            }
        }
        // Kept for the sample alone: nothing committed, so
        // the reader alone refuses rather than reading a
        // surface no store named.
        assert_eq!(
            renderer
                .draw_chain(&device, &[plane_reader(0x4000, 0x12, 0, 32)], clear, 0)
                .expect("depth reader alone"),
            GxmChainOutcome::Ineligible(IneligibleReason::Texture)
        );
        chain_drawn(
            renderer
                .draw_chain(&device, &[depth_writer(0x4)], clear, 0)
                .expect("depth store for sampling"),
        );
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[plane_reader(0x4000, 0x12, 0, 32)], clear, 0)
                .expect("depth reader across frames"),
        );
        sampled(&targets);
        // The stencil plane samples by its own address: a
        // masked-off NEVER draw replaces the reference with
        // 255, and a U8 binding reads it back white.
        let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = mark.gxp.as_mut().expect("gxp");
            gxp.blend_state[0] = 0;
            gxp.depth_write = false;
            gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 0xff, 0, 2, 0, 0, 0xff, 0xff, 0xff];
        }
        let mut mark_writer = scene(vec![mark]);
        mark_writer.depth_addr = 0x6000;
        mark_writer.stencil_addr = 0x6800;
        match renderer
            .draw_chain(
                &device,
                &[mark_writer, plane_reader(0x6800, 0x00, 5, 8)],
                clear,
                0,
            )
            .expect("stencil sampling chain")
        {
            GxmChainOutcome::Drawn(targets) => {
                assert!(
                    targets[1]
                        .rgba
                        .chunks_exact(4)
                        .all(|t| t == [255, 255, 255, 255]),
                    "stencil plane reads back through its U8 binding"
                );
            }
            GxmChainOutcome::Ineligible(IneligibleReason::StencilState) => {
                eprintln!("no stencil attachment on this host - skipping stencil sample");
                break 'sampling;
            }
            GxmChainOutcome::Ineligible(reason) => {
                panic!("stencil sampling chain refused: {}", reason.as_str())
            }
        }
        // X8U24 reads both planes in one texel: DS order
        // puts the strip's depth in red and the marked
        // stencil in green.
        let mut strip = far([1.0, 0.0, 0.0, 1.0], -1.0);
        strip.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = mark.gxp.as_mut().expect("gxp");
            gxp.blend_state[0] = 0;
            gxp.depth_write = false;
            gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 0xff, 0, 2, 0, 0, 0xff, 0xff, 0xff];
        }
        let mut combined = scene(vec![strip, mark]);
        combined.depth_addr = 0x8000;
        combined.stencil_addr = 0x8800;
        let targets = chain_drawn(
            renderer
                .draw_chain(
                    &device,
                    &[combined, plane_reader(0x8000, 0x15, 1, 32)],
                    clear,
                    0,
                )
                .expect("combined depth-stencil sampling chain"),
        );
        assert_eq!(texel(&targets[1].rgba, 0, 0), [0, 255, 0, 255]);
        assert_eq!(texel(&targets[1].rgba, 7, 0), [255, 255, 0, 255]);
    }

    // An overlapping staged store retires the committed
    // surface it overwrote: the load behind it in the same
    // chain starts cleared and paints, never resurrecting
    // the near depth committed under the overlapped key.
    let mut near_store = store_scene.clone();
    near_store.target.as_mut().expect("target").data_addr = 0x18000;
    near_store.depth_addr = 0x10000;
    chain_drawn(
        renderer
            .draw_chain(&device, &[near_store], blue, 0)
            .expect("near depth store"),
    );
    let mut overlap_store = store_scene.clone();
    overlap_store.target.as_mut().expect("target").data_addr = 0x18800;
    overlap_store.depth_addr = 0x10040;
    let targets = chain_drawn(
        renderer
            .draw_chain(
                &device,
                &[overlap_store, load_scene(0x19000, 0x10000)],
                blue,
                0,
            )
            .expect("overlapping store then load"),
    );
    assert!(
        targets[1]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255]),
        "load behind an overlapping store starts cleared"
    );
    // A colour pass over a retained depth surface retires
    // it within the chain and across frames: the load
    // behind it, and the next frame's, both paint.
    let mut near_store = store_scene.clone();
    near_store.target.as_mut().expect("target").data_addr = 0x19800;
    near_store.depth_addr = 0x11000;
    chain_drawn(
        renderer
            .draw_chain(&device, &[near_store], blue, 0)
            .expect("near depth store"),
    );
    let mut colour_over = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    colour_over.target.as_mut().expect("target").data_addr = 0x11000;
    let targets = chain_drawn(
        renderer
            .draw_chain(
                &device,
                &[colour_over, load_scene(0x1a000, 0x11000)],
                blue,
                0,
            )
            .expect("colour over depth then load"),
    );
    assert!(
        targets[1]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255]),
        "load behind a colour write over its surface starts cleared"
    );
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x1a000, 0x11000)], blue, 0)
            .expect("depth load after colour commit"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255]),
        "colour commit retired the depth it overwrote"
    );
    // A depth store over a colour target supersedes its
    // image: the composition behind it clears instead of
    // loading the red pass, and the next frame's first pass
    // clears too, the depth commit having retired the
    // colour recorded at the same commit.
    let mut red_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    red_target.target.as_mut().expect("target").data_addr = 0x13000;
    let mut depth_over = store_scene.clone();
    depth_over.target.as_mut().expect("target").data_addr = 0x14000;
    depth_over.depth_addr = 0x13000;
    let strip = |rect: [u32; 4]| {
        let mut strip = draw([0.0, 1.0, 0.0, 1.0]);
        strip.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect,
        };
        let mut strip_scene = scene(vec![strip]);
        strip_scene.target.as_mut().expect("target").data_addr = 0x13000;
        strip_scene
    };
    let targets = chain_drawn(
        renderer
            .draw_chain(
                &device,
                &[red_target, depth_over, strip([0, 0, 1, 3])],
                blue,
                0,
            )
            .expect("depth over colour then composition"),
    );
    assert_eq!(texel(&targets[2].rgba, 0, 0), [0, 255, 0, 255]);
    assert_eq!(
        texel(&targets[2].rgba, 7, 0),
        [0, 0, 255, 255],
        "composition behind a depth store clears, not loads"
    );
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[strip([7, 0, 8, 3])], blue, 0)
            .expect("first pass after depth commit"),
    );
    assert_eq!(
        texel(&targets[0].rgba, 0, 0),
        [0, 0, 255, 255],
        "depth commit retired the recorded colour"
    );
    assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 255, 0, 255]);
    // A superseded image is not recorded even when a later
    // colour write retires the depth store that superseded
    // it before commit: the red target the overlapping store
    // replaced does not resurrect behind the colour pass
    // that killed the store, so its next first pass clears.
    let mut red_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    red_target.target.as_mut().expect("target").data_addr = 0x20000;
    let mut depth_over = store_scene.clone();
    depth_over.target.as_mut().expect("target").data_addr = 0x21000;
    depth_over.depth_addr = 0x20040;
    let mut colour_over = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    colour_over.target.as_mut().expect("target").data_addr = 0x20080;
    chain_drawn(
        renderer
            .draw_chain(&device, &[red_target, depth_over, colour_over], blue, 0)
            .expect("superseded colour behind a retired store"),
    );
    let mut strip_scene = strip([7, 0, 8, 3]);
    strip_scene.target.as_mut().expect("target").data_addr = 0x20000;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[strip_scene], blue, 0)
            .expect("first pass after superseded colour"),
    );
    assert_eq!(
        texel(&targets[0].rgba, 0, 0),
        [0, 0, 255, 255],
        "superseded colour was not recorded at commit"
    );
    assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 255, 0, 255]);
    // Empty and all-skipped scenes part ways exactly as on
    // the wgpu chain: an empty scene stores nothing, an
    // all-skipped scene loads and stores as named, and an
    // all-skipped store alone replaces the near depth with
    // its clear.
    let mut near_store = store_scene.clone();
    near_store.target.as_mut().expect("target").data_addr = 0x1b000;
    near_store.depth_addr = 0x16000;
    chain_drawn(
        renderer
            .draw_chain(&device, &[near_store], blue, 0)
            .expect("near depth store"),
    );
    let mut empty = scene(vec![]);
    empty.target.as_mut().expect("target").data_addr = 0x17000;
    empty.depth_addr = 0x16000;
    empty.zls_control = 0x4;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &empty, blue)
            .expect("empty scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x17800, 0x16000)], blue, 0)
            .expect("depth load after empty scene"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 0, 255, 255]),
        "an empty scene stored nothing over the near depth"
    );
    let skipped_scene = |zls_control: u32| {
        let mut zero = draw([1.0, 0.0, 0.0, 1.0]);
        zero.index_count = 0;
        zero.gxp.as_mut().expect("gxp").index_count = 0;
        let mut skipped = scene(vec![zero]);
        skipped.target.as_mut().expect("target").data_addr = 0x17000;
        skipped.depth_addr = 0x16000;
        skipped.zls_control = zls_control;
        skipped
    };
    let pixels = drawn(
        renderer
            .draw_scene(&device, &skipped_scene(0x2 | 0x4), blue)
            .expect("all-skipped load and store"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x17800, 0x16000)], blue, 0)
            .expect("depth load after all-skipped hand-off"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 0, 255, 255]),
        "all-skipped load and store kept the near depth"
    );
    drawn(
        renderer
            .draw_scene(&device, &skipped_scene(0x4), blue)
            .expect("all-skipped store alone"),
    );
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x17800, 0x16000)], blue, 0)
            .expect("depth load after all-skipped store"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255]),
        "all-skipped store alone kept its cleared depth"
    );

    // Stencil rides the same retained image: a masked-off
    // NEVER draw replaces the reference and stores it, then
    // an EQUAL draw in another target paints only because
    // the stencil loaded; a different reference does not.
    let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = mark.gxp.as_mut().expect("gxp");
        gxp.blend_state[0] = 0;
        gxp.depth_write = false;
        gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 1, 0, 2, 0, 0, 0xff, 0xff, 1];
    }
    let mut mark_scene = scene(vec![mark]);
    mark_scene.depth_addr = 0xb000;
    mark_scene.zls_control = 0x4;
    let paint_scene = |target: u32, reference: u32| {
        let mut paint = draw([0.0, 1.0, 0.0, 1.0]);
        let gxp = paint.gxp.as_mut().expect("gxp");
        gxp.depth_write = false;
        gxp.stencil = [
            2 << 25,
            0,
            0,
            0,
            0xff,
            0xff,
            reference,
            2 << 25,
            0,
            0,
            0,
            0xff,
            0xff,
            reference,
        ];
        let mut paint = scene(vec![paint]);
        paint.target.as_mut().expect("target").data_addr = target;
        paint.depth_addr = 0xb000;
        paint.zls_control = 0x2;
        paint
    };
    match renderer
        .draw_chain(&device, &[mark_scene, paint_scene(0x7000, 1)], blue, 0)
        .expect("stencil hand-off chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert!(
                targets[1]
                    .rgba
                    .chunks_exact(4)
                    .all(|t| t == [0, 255, 0, 255]),
                "stencil loaded from the stored surface paints"
            );
            let targets = chain_drawn(
                renderer
                    .draw_chain(&device, &[paint_scene(0x7800, 2)], blue, 0)
                    .expect("stencil mismatch load"),
            );
            assert!(
                targets[0]
                    .rgba
                    .chunks_exact(4)
                    .all(|t| t == [0, 0, 255, 255]),
                "a different stencil reference does not paint"
            );
        }
        GxmChainOutcome::Ineligible(IneligibleReason::StencilState) => {
            eprintln!("no stencil attachment on this host - skipping stencil");
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("stencil hand-off chain refused: {}", reason.as_str())
        }
    }
}

#[test]
fn written_texture_over_own_depth_plane_draws() {
    // The measured refusal: a 720x408 written texture at the
    // scene's own depth address, colour target elsewhere.
    let mut tex = textured_draw(2, 0.0, 1.0)
        .gxp
        .expect("gxp")
        .textures[0]
        .tex
        .clone();
    tex.data_addr = 0x8ac5_fec0;
    tex.width = 720;
    tex.height = 408;
    tex.row_bytes = 720 * 4;
    tex.guest_bytes_unwritten = false;
    assert!(!own_surface_sample_refused(&tex, 0x8a1c_0000, 720 * 408 * 4));
    // Unwritten bytes alone draw (an unclaimed placeholder
    // is guest truth); the scene's own colour target still
    // refuses.
    tex.guest_bytes_unwritten = true;
    assert!(!own_surface_sample_refused(&tex, 0x8a1c_0000, 720 * 408 * 4));
    tex.guest_bytes_unwritten = false;
    assert!(own_surface_sample_refused(&tex, 0x8ac5_fec0, 720 * 408 * 4));
}

#[test]
fn pooled_scene_resources_fit_only_their_exact_shape() {
    let shape = SceneShape {
        width: 720,
        height: 408,
        colour_format: vk::Format::R8G8B8A8_UNORM,
        depth_format: vk::Format::D32_SFLOAT_S8_UINT,
        samples: 1,
        colour_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT,
        depth_usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        seed: false,
        dest: false,
        render_pass: vk::RenderPass::null(),
    };
    let meta = ScenePoolMeta {
        shape,
        buffers: [4096, 8192, 720 * 408 * 4],
        descriptors: [8, 2, 16, 16],
        sets: 20,
    };
    let needs = SceneNeeds {
        shape,
        buffers: [1024, 8192, 720 * 408 * 4],
        descriptors: [8, 0, 4, 4],
        sets: 12,
    };
    assert!(meta.fits(&needs));
    // A larger arena, descriptor count or set count than the
    // pooled resources hold never fits: reuse must not shrink
    // what a scene binds.
    assert!(!meta.fits(&SceneNeeds {
        buffers: [8192, 0, 0],
        ..needs
    }));
    assert!(!meta.fits(&SceneNeeds {
        descriptors: [9, 0, 0, 0],
        ..needs
    }));
    assert!(!meta.fits(&SceneNeeds { sets: 21, ..needs }));
    // Any shape difference - extent, usage, a seed or dest
    // image the pooled set lacks - never fits either.
    assert!(!meta.fits(&SceneNeeds {
        shape: SceneShape {
            width: 960,
            ..shape
        },
        ..needs
    }));
    assert!(!meta.fits(&SceneNeeds {
        shape: SceneShape {
            colour_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_DST,
            ..shape
        },
        ..needs
    }));
    assert!(!meta.fits(&SceneNeeds {
        shape: SceneShape { dest: true, ..shape },
        ..needs
    }));
}
